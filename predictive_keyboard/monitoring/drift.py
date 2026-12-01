"""Data drift detection via KL divergence.

The blueprint's monitoring loop: compare the distribution of words seen at
serving time against the training distribution. When KL(P_train || P_live)
exceeds the threshold for the current window, the model is drifting and the
retraining loop kicks in (the LinkedIn pattern).
"""

from __future__ import annotations

import math
import threading
from collections import deque


class DriftDetector:
    def __init__(
        self,
        train_distribution: dict[str, float],
        window_tokens: int = 4000,
        threshold: float = 0.35,
        smoothing: float = 1e-6,
    ):
        self.train_distribution = train_distribution
        self.smoothing = smoothing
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
    def kl(self) -> float:
        """KL(P_train || P_live) over the shared+smoothed support."""
        with self._lock:
            n = len(self._window)
            if n == 0:
                return 0.0
            live = {w: c / n for w, c in self._counts.items()}
            words = set(self.train_distribution) | set(live)
            kl = 0.0
            for w in words:
                p = self.train_distribution.get(w, 0.0) + self.smoothing
                q = live.get(w, 0.0) + self.smoothing
                kl += p * math.log(p / q)
            return kl

    def snapshot(self) -> dict:
        kl = self.kl()
        return {
            "kl": round(kl, 4),
            "threshold": self.threshold,
            "window_tokens": len(self._window),
            "drifted": kl > self.threshold,
        }
