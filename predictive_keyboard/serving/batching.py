"""Request micro-batching.

Combines concurrent prediction requests into one forward pass (the blueprint's
"request batching: combine N requests into one batch for ~10x throughput").
Requests arriving within ``window_ms`` of each other are grouped up to
``max_batch`` items; the model runs once per group in a worker thread.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, List


class MicroBatcher:
    def __init__(self, predict_fn: Callable[[List[Any]], List[Any]], window_ms: int = 20, max_batch: int = 64):
        self.predict_fn = predict_fn
        self.window_ms = window_ms
        self.max_batch = max_batch
        self._pending: list[tuple[Any, asyncio.Future]] = []
        self._lock = asyncio.Lock()
        self._flush_task: asyncio.Task | None = None
        self.batches = 0
        self.requests = 0
        self.batch_sizes: list[int] = []

    async def submit(self, item: Any) -> Any:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        async with self._lock:
            self._pending.append((item, fut))
            if len(self._pending) >= self.max_batch:
                await self._flush_locked()
            elif self._flush_task is None:
                self._flush_task = asyncio.create_task(self._delayed_flush())
        return await fut

    async def _delayed_flush(self) -> None:
        await asyncio.sleep(self.window_ms / 1000.0)
        async with self._lock:
            self._flush_task = None
            await self._flush_locked()

    async def _flush_locked(self) -> None:
        if not self._pending:
            return
        batch, self._pending = self._pending, []
        items = [item for item, _ in batch]
        self.batches += 1
        self.requests += len(items)
        self.batch_sizes.append(len(items))
        try:
            results = await asyncio.to_thread(self.predict_fn, items)
            if len(results) != len(items):
                raise RuntimeError("predict_fn returned wrong number of results")
            for (_, fut), res in zip(batch, results):
                if not fut.done():
                    fut.set_result(res)
        except Exception as exc:  # resolve every waiter with the failure
            for _, fut in batch:
                if not fut.done():
                    fut.set_exception(exc)

    def stats(self) -> dict:
        sizes = self.batch_sizes[-200:]
        return {
            "batches": self.batches,
            "requests": self.requests,
            "avg_batch_size": round(sum(sizes) / len(sizes), 2) if sizes else 0.0,
        }
