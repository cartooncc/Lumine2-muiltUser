"""Exercise the actual ASGI routes and history bookkeeping without CUDA."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash.players import read_keys
from tests.bench_players import benchmark
from tests.server_harness import load_server
from tests.test_decode_guard import ACTION, thought


class PlayerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ns = ns = load_server()
        self.keys = ["a" * 43, "b" * 43]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "players.keys"
        self.path.write_text("\n".join(self.keys))
        self.entered, self.resume = threading.Event(), threading.Event()
        self.prefills, self.compactions = [], []

        def executor(weights):
            ex = SimpleNamespace(w=weights, max_len=8192, kv_seq=torch.tensor(0), mtp_seq=torch.tensor(0),
                                 reasoning_temperature=1., reasoning_top_p=.95, action_temperature=1.,
                                 warmup=Mock(), set_action_only=Mock())
            ex.reset = ex.kv_seq.zero_
            return ex

        processor = SimpleNamespace(tokenizer=object(), image_processor=SimpleNamespace(
            patch_size=16, merge_size=2, temporal_patch_size=2))
        ns.update(GraphExecutor=executor, _describe_gpu=Mock(return_value={}),
                  _prefill_and_decode=self.decode, _compact_reasoning=self.compact,
                  _async_context_compact_enabled=lambda: True, _emit=Mock(), _idle_secs=60)
        with (patch.object(ns["engine"], "load_weights") as load,
              patch.object(ns["AutoProcessor"], "from_pretrained", return_value=processor),
              patch.object(ns["special_tokens"], "validate"),
              patch.object(torch.cuda, "Event"), patch.object(ns["triton_jit_guard"], "arm_guard",
                  return_value=dict(strict=False, warmup_specializations=0, warmup_jit_compiles=0))):
            ns["init_engine"](read_keys(self.path))
            load.assert_called_once()
        self.pool = ns["_players"]
        self.addCleanup(self.pool.worker.shutdown)
        self.addCleanup(self.resume.set)
        self.a, self.b = self.pool.players.values()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=ns["app"]),
                                        base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    def decode(self, messages, *args, **kwargs):
        state, ex = self.ns["_session"]()
        frame = messages[-1]["content"]
        self.prefills.append((self.pool.current.get().index, frame, state.req.pos))
        if frame == "block":
            self.entered.set()
            assert self.resume.wait(5)
        if frame == "fail":
            raise RuntimeError("decode failed")
        state.context_initialized = True
        state.req.pos += len(frame)
        state.req.rope_pos = state.req.pos
        ex.kv_seq.fill_(state.req.pos)
        thinking = frame.startswith("think")
        return (thought(frame) if thinking else ACTION), len(frame), dict(
            started_thinking=thinking, forced_thinking=False, carried_prev=0, net_mtp=0,
            n_prefill_tok=1, n_generated=1, n_image_tok=0, tail_unbacked=False, image_wh=None,
            accept_rate=1., slot_accept_rates=[], n_steps=1, preprocess_ms=0., prefill_ms=0.,
            decode_ms=0., close_ms=0.)

    def compact(self):
        state, ex = self.ns["_session"]()
        self.compactions.append((ex, state.pending_reasoning_turn[0]["content"]))

    def headers(self, index):
        return {"Authorization": f"Bearer {self.keys[index]}"}

    async def chat(self, index, text, stream=False):
        return await self.client.post("/v1/chat/completions", headers=self.headers(index), json={
            "messages": [{"role": "user", "content": text}],
            "include_reasoning_context": True, "stream": stream,
        })

    async def health(self, index):
        response = await self.client.get("/health", headers=self.headers(index))
        self.assertEqual(response.status_code, 200)
        return response.json()

    async def test_benchmark_with_bundled_frames(self):
        def simulate(messages, *args, **kwargs):
            frame = messages[-1]["content"][0]["image_url"]["url"]
            return self.decode([{"content": frame[:10]}])

        self.ns.update(_prefill_and_decode=simulate, _measure_system_prefix=lambda _: 0, _reasoning=False)
        await benchmark(self.client, self.keys, 3)

    async def test_fail_closed_and_one_weight_load(self):
        self.assertIs(self.a.executor.w, self.b.executor.w)
        self.assertIsNot(self.a.executor, self.b.executor)
        self.assertIsNot(self.a.state.req, self.b.state.req)
        with self.assertRaises(LookupError):
            self.ns["_session"]()
        for value in ("", "short", "a" * 43 + "\n" + "a" * 43):
            self.path.write_text(value)
            with self.assertRaises(ValueError):
                read_keys(self.path)
        for method, route in (("GET", "/health"), ("POST", "/reset"), ("POST", "/v1/chat/completions")):
            for auth in ("", "Bearer unknown", "Basic " + self.keys[0]):
                result = await self.client.request(method, route, headers={"Authorization": auth})
                self.assertEqual(result.status_code, 401)

    async def test_overlap_sse_same_player_conflict_and_reset(self):
        first = asyncio.create_task(self.chat(0, "block"))
        self.assertTrue(await asyncio.to_thread(self.entered.wait, 3))
        second = asyncio.create_task(self.chat(1, "other-player", stream=True))
        async with asyncio.timeout(2):
            while not self.b.busy.locked():
                await asyncio.sleep(.001)
            self.assertFalse(second.done())
            self.assertTrue((await self.health(1))["session_busy"])
            self.assertEqual((await self.chat(0, "duplicate")).status_code, 409)
            self.assertEqual((await self.client.post("/reset", headers=self.headers(1))).status_code, 409)
        self.resume.set()
        first, second = await asyncio.gather(first, second)
        self.assertEqual((first.status_code, second.status_code), (200, 200))
        self.assertIn("queue_ms", json.loads(first.headers["X-Evaluation-Timing"]))
        self.assertIn("data: [DONE]", second.text)
        self.assertEqual(self.prefills, [(1, "block", 0), (2, "other-player", 0)])
        self.assertEqual((await self.health(0))["kv_seq"], 5)
        self.assertEqual((await self.health(1))["kv_seq"], 12)
        self.assertEqual((await self.client.post("/reset", headers=self.headers(0))).status_code, 200)
        self.assertEqual((await self.health(0))["kv_seq"], 0)
        await self.chat(1, "next")
        self.assertEqual(self.prefills[-1], (2, "next", 12))
        self.assertFalse(self.a.state.history)
        self.assertEqual(self.b.state.history[0]["content"], "other-player")

    async def test_compaction_context_and_idle_reset_are_private(self):
        await asyncio.gather(self.chat(0, "think A"), self.chat(1, "think B"))
        ra, rb = await asyncio.gather(self.chat(0, "A"), self.chat(1, "B"))
        for response, player, text in [(ra, self.a, "think A"), (rb, self.b, "think B")]:
            history = response.json()["reasoning_context"]["history"]
            self.assertEqual([pair[0]["content"] for pair in history], [text])
            self.assertIn((player.executor, text), self.compactions)
        self.assertEqual(len(self.compactions), 2)
        self.a.state.last_request_ts = 1
        self.assertEqual((await self.chat(0, "A")).json()["reasoning_context"]["history"], [])
        self.assertEqual((await self.health(1))["reasoning_rounds"], 1)

    async def test_cancel_queued_frame_before_it_reaches_the_gpu(self):
        first = asyncio.create_task(self.chat(0, "block"))
        self.assertTrue(await asyncio.to_thread(self.entered.wait, 3))
        submitted = threading.Event()
        submit = self.pool.submit

        def observe(player, fn):
            future = submit(player, fn)
            submitted.set()
            return future

        with patch.object(self.pool, "submit", observe):
            queued = asyncio.create_task(self.chat(1, "stale"))
            self.assertTrue(await asyncio.to_thread(submitted.wait, 3))
            queued.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await queued
        self.assertFalse(self.b.busy.locked())
        self.resume.set()
        await first
        self.assertEqual((await self.chat(1, "new")).status_code, 200)
        self.assertEqual(self.prefills, [(1, "block", 0), (2, "new", 0)])

    async def test_cancellation_and_error_release_only_their_own_slots(self):
        first = asyncio.create_task(self.chat(0, "block"))
        self.assertTrue(await asyncio.to_thread(self.entered.wait, 3))
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual((await self.chat(0, "retry")).status_code, 409)
        self.resume.set()
        self.assertEqual((await self.chat(1, "fail")).status_code, 500)
        self.assertEqual((await self.chat(1, "recover")).status_code, 200)
        self.assertEqual((await self.chat(0, "retry")).status_code, 200)
        self.assertEqual(self.prefills[-1], (1, "retry", 5))
