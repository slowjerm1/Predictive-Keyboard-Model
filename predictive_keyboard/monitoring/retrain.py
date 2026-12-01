"""Continuous learning loop: drift -> retrain -> register candidate.

When drift is detected (or an operator triggers it), a fresh model is trained
on the current corpus and registered as a *candidate* version. If no
experiment is running, the candidate automatically enters shadow mode so its
predictions are compared against the live model before any promotion.
"""

from __future__ import annotations

import threading
import time
import traceback
from typing import Callable

from ..serving.ab import Experiment, save_experiment
from .drift import DriftDetector
from .metrics import MetricsStore


class RetrainController:
    def __init__(
        self,
        train_fn: Callable[[], dict],
        drift: DriftDetector,
        metrics: MetricsStore,
        experiment: Experiment,
        experiment_path,
        set_candidate_fn: Callable[[str], None],
        cooldown_seconds: int = 300,
    ):
        self.train_fn = train_fn
        self.drift = drift
        self.metrics = metrics
        self.experiment = experiment
        self.experiment_path = experiment_path
        self.set_candidate_fn = set_candidate_fn
        self.cooldown_seconds = cooldown_seconds
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.last_started_at: float | None = None
        self.last_result: dict | None = None
        self.history: list[dict] = []

    # ------------------------------------------------------------- state
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        return {
            "running": self.running,
            "last_started_at": self.last_started_at,
            "last_result": self.last_result,
            "history": self.history[-10:],
            "cooldown_seconds": self.cooldown_seconds,
        }

    # ------------------------------------------------------------- trigger
    def trigger(self, reason: str) -> dict:
        with self._lock:
            if self.running:
                return {"started": False, "reason": "already running"}
            if (
                self.last_started_at
                and time.time() - self.last_started_at < self.cooldown_seconds
            ):
                return {
                    "started": False,
                    "reason": f"cooldown ({self.cooldown_seconds}s) not elapsed",
                }
            self.last_started_at = time.time()
            self._thread = threading.Thread(
                target=self._run, args=(reason,), daemon=True, name="retrain-loop"
            )
            self._thread.start()
            self.metrics.record_event("retrain", f"retraining started: {reason}")
            return {"started": True, "reason": reason}

    def maybe_auto_trigger(self) -> None:
        snap = self.drift.snapshot()
        if snap["drifted"]:
            self.trigger(f"drift JS {snap['score']} > {snap['threshold']}")

    # ------------------------------------------------------------- worker
    def _run(self, reason: str) -> None:
        t0 = time.time()
        try:
            result = self.train_fn()
            version = result["version"]
            self.set_candidate_fn(version)
            exp = self.experiment
            if exp.mode == "off":
                exp.mode = "shadow"
                exp.candidate_version = version
                exp.name = f"auto-{version}"
                save_experiment(exp, self.experiment_path)
            elif exp.candidate_version is None:
                exp.candidate_version = version
                save_experiment(exp, self.experiment_path)
            self.last_result = {
                "ok": True,
                "reason": reason,
                "version": version,
                "metrics": result.get("metrics", {}),
                "seconds": round(time.time() - t0, 1),
            }
            self.metrics.record_event(
                "retrain",
                f"retraining finished: candidate '{version}' registered",
                version=version,
            )
        except Exception as exc:  # noqa: BLE001 - report, don't kill the server
            self.last_result = {
                "ok": False,
                "reason": reason,
                "error": str(exc),
                "traceback": traceback.format_exc()[-2000:],
                "seconds": round(time.time() - t0, 1),
            }
            self.metrics.record_event("retrain", f"retraining failed: {exc}")
        self.history.append({**self.last_result, "t": time.time()})
