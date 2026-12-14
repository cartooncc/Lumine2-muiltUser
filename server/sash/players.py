"""Fixed player slots sharing a single GPU worker and immutable weights."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import threading

from fastapi import HTTPException


def read_keys(path):
    """One random URL-safe token per line. Never log the credentials."""
    keys = []
    for line, token in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not token.strip():
            continue
        if not re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", token):
            raise ValueError(f"Expected a 32-128 character URL-safe key on line {line}")
        digest = hashlib.sha256(token.encode()).digest()
        if digest in keys:
            raise ValueError(f"Duplicate player key on line {line}")
        keys.append(digest)
    if not keys:
        raise ValueError("Player key file is empty")
    return keys


@dataclass
class Player:
    index: int
    state: object
    executor: object
    busy: threading.Lock = field(default_factory=threading.Lock)


class PlayerPool:
    """One job per player at a time. Only the worker touches shared GPU scratch."""

    def __init__(self, players):
        self.players = players
        self.current = ContextVar("current_player")
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="player-gpu")

    def authenticate(self, request):
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        player = self.players.get(hashlib.sha256(key.encode()).digest())
        if scheme.lower() != "bearer" or player is None:
            raise HTTPException(401, "Invalid player key", headers={"WWW-Authenticate": "Bearer"})
        return player

    def submit(self, player, fn):
        def run():
            token = self.current.set(player)
            try:
                return fn()
            finally:
                self.current.reset(token)
        return self.worker.submit(run)


class Turn:
    """Reserve before image decoding. A cancelled waiter may still own a running job."""

    def __init__(self, pool, player, legacy_lock):
        self.pool = pool
        self.player = player
        self.lock = player.busy if player is not None else legacy_lock
        self.future = None
        if not self.lock.acquire(blocking=False):
            raise HTTPException(409, "Model inference slot is busy")

    async def run(self, fn):
        if self.pool is None:
            return await asyncio.to_thread(fn)
        self.future = self.pool.submit(self.player, fn)
        return await asyncio.wrap_future(self.future)

    def release(self):
        if self.future is None or self.future.done():
            self.lock.release()
        else:
            # asyncio cancellation cannot stop an in-progress CUDA call.
            self.future.cancel()
            self.future.add_done_callback(lambda _: self.lock.release())
