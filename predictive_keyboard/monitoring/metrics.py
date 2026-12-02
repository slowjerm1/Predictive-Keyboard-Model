"""In-memory metrics store with periodic persistence and a dashboard snapshot.

Tracks request volume, latency percentiles, cache behaviour, A/B arms,
feedback (accepts) and drift over time -- everything the live dashboard shows.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from collections import deque
from pathlib import Path

_MINUTE = 60


def _now() -> float:
    return time.time()


class MetricsStore:
    def __init__(self, history_minutes: int = 30):
        self._lock = threading.Lock()
        self.started_at = _now()
        self.requests_total = 0
        self.requests_by_version: dict[str, int] = {}
        self.accepts_by_version: dict[str, int] = {}
        self.shadow_runs = 0
        self.shadow_agreements = 0
        self.errors = 0
        self.latencies_ms: deque[float] = deque(maxlen=2000)
        self.requests_timeline: deque[dict] = deque(maxlen=history_minutes)   # {"t": minute, "count": n}
        self.latency_timeline: deque[dict] = deque(maxlen=history_minutes)    # {"t": minute, "sum": x, "count": n}
        self.drift_timeline: deque[dict] = deque(maxlen=history_minutes)      # {"t": minute, "score": x}
        self.recent_suggestions: deque[dict] = deque(maxlen=100)
        self.events: deque[dict] = deque(maxlen=200)                          # training/retrain/system events

    # ------------------------------------------------------------- record
    def record_suggestion(
        self,
        *,
        context: str,
        version: str,
        top3: list[dict],
        latency_ms: float,
        cached: bool,
        arm: str,
    ) -> None:
        minute = int(_now() // _MINUTE) * _MINUTE
        with self._lock:
            self.requests_total += 1
            self.requests_by_version[version] = self.requests_by_version.get(version, 0) + 1
            self.latencies_ms.append(latency_ms)
            self._bump_timeline(self.requests_timeline, minute, "count", 1)
            self._bump_timeline(self.latency_timeline, minute, "sum", latency_ms)
            self._bump_timeline(self.latency_timeline, minute, "count", 1)
            self.recent_suggestions.appendleft(
                {
                    "t": _now(),
                    "context": context[-60:],
                    "version": version,
                    "arm": arm,
                    "top3": [d["word"] for d in top3],
                    "latency_ms": round(latency_ms, 1),
                    "cached": cached,
                }
            )

    def record_shadow(self, agree_top1: bool) -> None:
        with self._lock:
            self.shadow_runs += 1
            self.shadow_agreements += int(agree_top1)

    def record_feedback(self, version: str, accepted: bool = True) -> None:
        with self._lock:
            if accepted:
                self.accepts_by_version[version] = self.accepts_by_version.get(version, 0) + 1

    def record_drift(self, score: float) -> None:
        minute = int(_now() // _MINUTE) * _MINUTE
        with self._lock:
            self._bump_timeline(self.drift_timeline, minute, "score", score, agg="max")

    def record_error(self) -> None:
        with self._lock:
            self.errors += 1

    def record_event(self, kind: str, message: str, **extra) -> None:
        with self._lock:
            self.events.appendleft({"t": _now(), "kind": kind, "message": message, **extra})

    # ------------------------------------------------------------- internals
    @staticmethod
    def _bump_timeline(timeline: deque, minute: int, key: str, value: float, agg: str = "sum") -> None:
        if timeline and timeline[-1]["t"] == minute:
            if agg == "max":
                timeline[-1][key] = max(timeline[-1].get(key, value), value)
            else:
                timeline[-1][key] = timeline[-1].get(key, 0) + value
        else:
            timeline.append({"t": minute, key: value})

    # ------------------------------------------------------------- snapshot
    def snapshot(self) -> dict:
        with self._lock:
            lats = sorted(self.latencies_ms)
            pct = lambda p: round(lats[min(len(lats) - 1, int(len(lats) * p))], 1) if lats else 0.0
            total_feedback = sum(self.accepts_by_version.values())
            per_version = {}
            for v, n in self.requests_by_version.items():
                per_version[v] = {
                    "requests": n,
                    "accepts": self.accepts_by_version.get(v, 0),
                    "ctr": round(self.accepts_by_version.get(v, 0) / n, 4) if n else 0.0,
                }
            return {
                "uptime_seconds": round(_now() - self.started_at, 1),
                "requests_total": self.requests_total,
                "errors": self.errors,
                "latency_ms": {
                    "p50": pct(0.50),
                    "p95": pct(0.95),
                    "p99": pct(0.99),
                    "mean": round(statistics.mean(lats), 1) if lats else 0.0,
                },
                "per_version": per_version,
                "accepts_total": total_feedback,
                "shadow": {
                    "runs": self.shadow_runs,
                    "top1_agreement": round(self.shadow_agreements / self.shadow_runs, 4)
                    if self.shadow_runs
                    else None,
                },
                "requests_timeline": list(self.requests_timeline),
                "latency_timeline": [
                    {**row, "avg": round(row["sum"] / row["count"], 1) if row.get("count") else 0.0}
                    for row in self.latency_timeline
                ],
                "drift_timeline": list(self.drift_timeline),
                "recent_suggestions": list(self.recent_suggestions),
                "events": list(self.events),
            }

    # ------------------------------------------------------------- persistence
    def persist(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.snapshot()), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        with self._lock:
            self.requests_total = data.get("requests_total", 0)
            self.requests_by_version = {
                v: d["requests"] for v, d in data.get("per_version", {}).items()
            }
            self.accepts_by_version = {
                v: d["accepts"] for v, d in data.get("per_version", {}).items()
            }
            self.shadow_runs = data.get("shadow", {}).get("runs", 0)
            agree = data.get("shadow", {}).get("top1_agreement")
            self.shadow_agreements = round(agree * self.shadow_runs) if agree is not None else 0
            self.errors = data.get("errors", 0)
            self.latencies_ms.extend(
                [row["avg"] for row in data.get("latency_timeline", [])]
            )
            self.requests_timeline.extend(data.get("requests_timeline", []))
            self.latency_timeline.extend(data.get("latency_timeline", []))
            self.drift_timeline.extend(data.get("drift_timeline", []))
            # snapshot lists are newest-first, matching appendleft() semantics
            self.recent_suggestions.extend(data.get("recent_suggestions", []))
            self.events.extend(data.get("events", []))
