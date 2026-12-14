"""Measure concurrent turns on a fresh local server with two dedicated test keys."""
import argparse
import asyncio
import base64
import json
import math
from pathlib import Path
import time

import httpx

from sash.protocol.action_validation import parse_output


async def benchmark(client, keys, rounds):
    if len(keys) != 2 or keys[0] == keys[1]:
        raise ValueError("Provide exactly two distinct test keys")
    headers = [{"Authorization": f"Bearer {key}"} for key in keys]

    async def health(i):
        return (await client.get("/health", headers=headers[i])).raise_for_status().json()

    status = await asyncio.gather(health(0), health(1))
    if any(h.get("player_slots", 1) < 2 or h["total_turns"] or h["busy"] for h in status):
        raise RuntimeError("Start a fresh multi-player server with unused test keys")
    root = Path(__file__).resolve().parents[1] / "sash"
    mode = "Adaptive Thinking" if status[0]["reasoning"] else "Instant"
    prompt = (root / "assets/default_prompt.txt").read_text(encoding="utf-8")
    prompt = prompt.replace("<thinking_mode>", mode).replace("<instruction>", "Explore the area.")
    frames = [base64.b64encode((root / f"bench_assets/frame_{i}.jpg").read_bytes()).decode()
              for i in range(3)]

    async def send(i, step):
        url = "data:image/jpeg;base64," + frames[(step + i) % len(frames)]
        body = {"messages": [{"role": "system", "content": prompt},
                             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}
        start = time.perf_counter()
        response = await client.post("/v1/chat/completions", headers=headers[i], json=body)
        ms = (time.perf_counter() - start) * 1000
        parse_output(response.raise_for_status().json()["choices"][0]["message"]["content"])
        return ms, json.loads(response.headers["X-Evaluation-Timing"])["queue_ms"]

    samples = [[], []]
    for step in range(rounds):
        pair = await asyncio.gather(send(0, step), send(1, step))
        for i, sample in enumerate(pair):
            samples[i].append(sample)
    for i, turns in enumerate(samples):
        if (await health(i))["total_turns"] != rounds:
            raise RuntimeError("Unexpected session turn count")
        latency, queue = map(sorted, zip(*turns))
        print(f"Player {i+1} ({rounds} turns)   p50 {latency[(rounds-1)//2]:.1f} ms   "
              f"p95 {latency[math.ceil(rounds*.95)-1]:.1f} ms   max queue {queue[-1]:.1f} ms")
    (await client.post("/reset", headers=headers[0])).raise_for_status()
    if (await health(0))["episode_turns"] or not (await health(1))["episode_turns"]:
        raise RuntimeError("Reset isolation check failed")
    (await client.post("/reset", headers=headers[1])).raise_for_status()
    print("Independent turn counts and reset verified.")


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player-keys", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    keys = args.player_keys.read_text(encoding="utf-8-sig").splitlines()
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{args.port}", trust_env=False,
                                 timeout=120) as client:
        await benchmark(client, [key for key in keys if key.strip()], args.rounds)


if __name__ == "__main__":
    asyncio.run(main())
