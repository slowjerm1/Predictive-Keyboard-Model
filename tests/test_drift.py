import math

from predictive_keyboard.monitoring.drift import DriftDetector


def test_js_near_zero_when_same_distribution():
    dist = {"a": 0.5, "b": 0.3, "c": 0.2}
    det = DriftDetector(dist, window_tokens=100, threshold=0.1)
    det.update(["a"] * 50 + ["b"] * 30 + ["c"] * 20)
    assert det.js() < 0.02
    assert not det.snapshot()["drifted"]


def test_js_bounded_and_flags_drift():
    dist = {"a": 0.9, "b": 0.1}
    det = DriftDetector(dist, window_tokens=100, threshold=0.5)
    det.update(["z"] * 100)
    snap = det.snapshot()
    assert snap["metric"] == "jensen_shannon"
    assert 0 < snap["score"] <= math.log(2) + 1e-9  # bounded by ln 2
    assert snap["drifted"]


def test_no_explosion_on_unseen_words():
    """JS stays finite even when the live window misses most training words
    (the failure mode of raw KL)."""
    dist = {f"w{i}": 1 / 1000 for i in range(1000)}
    det = DriftDetector(dist, window_tokens=50, threshold=0.6)
    det.update(["a"] * 50)
    assert det.js() <= math.log(2) + 1e-9


def test_window_eviction():
    dist = {"a": 1.0}
    det = DriftDetector(dist, window_tokens=10, threshold=10)
    det.update(["a"] * 10)
    before = det.js()
    det.update(["z"] * 10)  # pushes all "a" tokens out of the window
    assert det.snapshot()["window_tokens"] == 10
    assert det.js() > before
