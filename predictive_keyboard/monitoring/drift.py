"""Data drift detection via Jensen-Shannon divergence.

The blueprint's monitoring loop: compare the distribution of words seen at
serving time against the training distribution. JS divergence is symmetric,
bounded ([0, ln 2]) and robust to support mismatch between the two
distributions -- unlike KL, it does not explode just because the live window
hasn't observed a rare training word yet. When JS(P_train, P_live) exceeds the
threshold for the current window, the model is drifting and the retraining
loop kicks in (the LinkedIn pattern).
"""

from __future__ import annotations

import math
import threading
from collections import deque

LN2 = math.log(2.0)


class DriftDetector:
    def __init__(
        self,
        train_distribution: dict[str, float],
        window_tokens: int = 4000,
        threshold: float = 0.35,
    ):
        self.train_distribution = train_distribution
        self.threshold = threshold
        self.window_tokens = window_tokens
        self._window: deque[str] = deque(maxlen=window_tokens)
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------- update
    def update(self, tokens: list[str]) -> None:
        with self._lock:
            for tok in tokens:
                if self._window.maxlen and len(self._window) == self._window.maxlen:
                    old = self._window[0]
                    self._counts[old] -= 1
                    if self._counts[old] <= 0:
                        del self._counts[old]
                self._window.append(tok)
                self._counts[tok] = self._counts.get(tok, 0) + 1

    # ------------------------------------------------------------- metrics
    def js(self) -> float:
        """Jensen-Shannon divergence between training and live word distributions."""
        with self._lock:
            n = len(self._window)
            if n == 0:
                return 0.0
            live = {w: c / n for w, c in self._counts.items()}
            js = 0.0
            for w in set(self.train_distribution) | set(live):
                p = self.train_distribution.get(w, 0.0)
                q = live.get(w, 0.0)
                m = 0.5 * (p + q)
                if p > 0 and m > 0:
                    js += 0.5 * p * math.log(p / m)
                if q > 0 and m > 0:
                    js += 0.5 * q * math.log(q / m)
            return js

    def snapshot(self) -> dict:
        score = self.js()
        return {
            "metric": "jensen_shannon",
            "score": round(score, 4),
            "threshold": self.threshold,
            "window_tokens": len(self._window),
            "drifted": score > self.threshold,
        }
