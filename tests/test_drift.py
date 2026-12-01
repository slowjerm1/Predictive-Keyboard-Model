from predictive_keyboard.monitoring.drift import DriftDetector


def test_kl_zero_when_same_distribution():
    dist = {"a": 0.5, "b": 0.3, "c": 0.2}
    det = DriftDetector(dist, window_tokens=100, threshold=0.1)
    det.update(["a"] * 50 + ["b"] * 30 + ["c"] * 20)
    assert det.kl() < 0.05
    assert not det.snapshot()["drifted"]


def test_kl_grows_with_drift():
    dist = {"a": 0.9, "b": 0.1}
    det = DriftDetector(dist, window_tokens=100, threshold=0.5)
    det.update(["z"] * 100)
    snap = det.snapshot()
    assert snap["kl"] > 0.5
    assert snap["drifted"]


def test_window_eviction():
    dist = {"a": 1.0}
    det = DriftDetector(dist, window_tokens=10, threshold=10)
    det.update(["a"] * 10)
    before = det.kl()
    det.update(["z"] * 10)  # pushes all "a" tokens out of the window
    assert det.snapshot()["window_tokens"] == 10
    assert det.kl() > before
