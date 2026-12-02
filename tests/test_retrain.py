"""Retraining controller: candidate takeover + automatic shadow promotion."""

from __future__ import annotations

from predictive_keyboard.monitoring.drift import DriftDetector
from predictive_keyboard.monitoring.metrics import MetricsStore
from predictive_keyboard.monitoring.retrain import RetrainController
from predictive_keyboard.serving.ab import Experiment, load_experiment


def _controller(tmp_path, experiment: Experiment, train_fn=None):
    candidates = []
    controller = RetrainController(
        train_fn=train_fn or (lambda: {"version": "v3", "metrics": {"val_loss": 2.0}}),
        drift=DriftDetector({"a": 1.0}),
        metrics=MetricsStore(),
        experiment=experiment,
        experiment_path=tmp_path / "experiment.json",
        set_candidate_fn=candidates.append,
        cooldown_seconds=0,
    )
    return controller, candidates


def test_retrain_takes_over_experiment_candidate(tmp_path):
    """A finished retrain becomes the candidate of a running experiment."""
    exp = Experiment(mode="ab", control_version="v1", candidate_version="v2", candidate_traffic=0.3)
    controller, candidates = _controller(tmp_path, exp)

    result = controller.trigger("drift")
    assert result["started"]
    controller._thread.join(timeout=10)

    status = controller.status()
    assert status["last_result"]["ok"] is True
    assert status["last_result"]["version"] == "v3"
    assert candidates == ["v3"]

    saved = load_experiment(tmp_path / "experiment.json")
    assert saved.candidate_version == "v3"  # new model supersedes old candidate
    assert saved.mode == "ab"  # running experiment keeps its mode


def test_retrain_opens_shadow_experiment_when_idle(tmp_path):
    exp = Experiment()  # mode "off"
    controller, _ = _controller(tmp_path, exp)
    controller.trigger("manual")
    controller._thread.join(timeout=10)

    saved = load_experiment(tmp_path / "experiment.json")
    assert saved.mode == "shadow"
    assert saved.candidate_version == "v3"


def test_retrain_reports_failures(tmp_path):
    def boom():
        raise RuntimeError("training exploded")

    exp = Experiment()
    controller, _ = _controller(tmp_path, exp, train_fn=boom)
    controller.trigger("manual")
    controller._thread.join(timeout=10)

    status = controller.status()
    assert status["last_result"]["ok"] is False
    assert "training exploded" in status["last_result"]["error"]


def test_cooldown_blocks_double_trigger(tmp_path):
    exp = Experiment()
    controller, _ = _controller(tmp_path, exp)
    controller.cooldown_seconds = 3600
    assert controller.trigger("first")["started"] is True
    controller._thread.join(timeout=10)
    second = controller.trigger("second")
    assert second["started"] is False
    assert "cooldown" in second["reason"]
