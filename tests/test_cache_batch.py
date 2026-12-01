import asyncio

from predictive_keyboard.serving.batching import MicroBatcher
from predictive_keyboard.serving.cache import LRUCache


def test_lru_eviction_and_stats():
    cache = LRUCache(max_size=2)
    cache.put("a", 1)
    cache.put("b", 2)
    hit, val = cache.get("a")
    assert hit and val == 1
    cache.put("c", 3)  # evicts least-recently-used "b"
    hit_b, _ = cache.get("b")
    hit_a, _ = cache.get("a")
    assert not hit_b and hit_a
    stats = cache.stats()
    assert stats["hits"] == 2 and stats["misses"] == 1
    assert stats["size"] == 2


def test_micro_batcher_groups_requests():
    calls = []

    def predict_fn(items):
        calls.append(list(items))
        return [i * 10 for i in items]

    async def run():
        batcher = MicroBatcher(predict_fn, window_ms=50, max_batch=8)
        results = await asyncio.gather(*(batcher.submit(i) for i in range(5)))
        return results, batcher

    results, batcher = asyncio.run(run())
    assert results == [0, 10, 20, 30, 40]
    assert batcher.batches == 1  # all 5 requests merged into one forward pass
    assert calls == [[0, 1, 2, 3, 4]]


def test_micro_batcher_max_batch_split():
    def predict_fn(items):
        return [i for i in items]

    async def run():
        batcher = MicroBatcher(predict_fn, window_ms=200, max_batch=3)
        return await asyncio.gather(*(batcher.submit(i) for i in range(7))), batcher

    results, batcher = asyncio.run(run())
    assert results == list(range(7))
    assert batcher.batches >= 2  # 7 items with max_batch=3 -> multiple forward passes
