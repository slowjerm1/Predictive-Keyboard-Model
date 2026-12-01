import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(sandbox, monkeypatch):
    """Serving app wired to the sandboxed artifacts tree (two model versions)."""
    from predictive_keyboard import config

    root = sandbox["root"]
    monkeypatch.setattr(config, "FEATURE_STORE_DIR", root / "feature_store")
    monkeypatch.setattr(config, "REGISTRY_DIR", root / "registry")
    monkeypatch.setattr(config, "METRICS_PATH", root / "metrics.json")
    monkeypatch.setattr(config, "EXPERIMENT_PATH", root / "experiment.json")

    import predictive_keyboard.serving.app as app_module

    app_module.predictor = app_module.Predictor()
    with TestClient(app_module.app) as c:
        yield c


def test_health(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_suggest_returns_top3(client, sandbox):
    res = client.get("/api/suggest", params={"context": "holmes looked at the"})
    assert res.status_code == 200
    body = res.json()
    assert len(body["suggestions"]) == 3
    assert all("word" in s and "prob" in s for s in body["suggestions"])
    assert body["version"] == sandbox["v1"]
    assert body["words"] == ["looked", "at", "the"]
    probs = [s["prob"] for s in body["suggestions"]]
    assert probs == sorted(probs, reverse=True)


def test_suggest_rejects_empty(client):
    assert client.get("/api/suggest", params={"context": "  "}).status_code == 400


def test_cache_hit_on_repeat(client):
    first = client.get("/api/suggest", params={"context": "it is a very"}).json()
    second = client.get("/api/suggest", params={"context": "it is a very"}).json()
    assert first["cached"] is False
    assert second["cached"] is True
    assert first["suggestions"] == second["suggestions"]


def test_feedback_recorded(client, sandbox):
    res = client.post(
        "/api/feedback",
        json={"context": "it is a very", "word": "good", "version": sandbox["v1"]},
    )
    assert res.status_code == 200
    metrics = client.get("/api/metrics").json()
    assert metrics["accepts_total"] >= 1


def test_metrics_snapshot_shape(client):
    client.get("/api/suggest", params={"context": "holmes looked at the"})
    m = client.get("/api/metrics").json()
    for key in ("requests_total", "latency_ms", "cache", "batching", "drift", "experiment", "models"):
        assert key in m
    assert m["requests_total"] >= 1
    assert "score" in m["drift"]


def test_ab_routing_deterministic(client, sandbox):
    client.post(
        "/api/experiment",
        json={"mode": "ab", "candidate_version": sandbox["v2"], "candidate_traffic": 1.0},
    )
    a = client.get("/api/suggest", params={"context": "we were at the", "request_id": "user-42"}).json()
    b = client.get("/api/suggest", params={"context": "we were at the", "request_id": "user-42"}).json()
    assert a["arm"] == "candidate" and a["version"] == sandbox["v2"]
    assert b["version"] == a["version"]  # deterministic assignment

    client.post("/api/experiment", json={"mode": "ab", "candidate_traffic": 0.0})
    c = client.get("/api/suggest", params={"context": "we were at the", "request_id": "user-42"}).json()
    assert c["arm"] == "control" and c["version"] == sandbox["v1"]


def test_shadow_mode(client, sandbox):
    client.post(
        "/api/experiment",
        json={"mode": "shadow", "candidate_version": sandbox["v2"]},
    )
    res = client.get("/api/suggest", params={"context": "i have a very"}).json()
    assert res["version"] == sandbox["v1"]  # users always see control in shadow mode
    assert res["shadow"] is not None
    assert res["shadow"]["version"] == sandbox["v2"]
    assert "agree" in res["shadow"]

    metrics = client.get("/api/metrics").json()
    assert metrics["shadow"]["runs"] >= 1


def test_model_endpoints(client, sandbox):
    listing = client.get("/api/models").json()
    assert listing[sandbox["v1"]]["role"] in ("active", "archived")
    assert client.post(f"/api/models/{sandbox['v2']}/activate").status_code == 200
    listing = client.get("/api/models").json()
    assert listing[sandbox["v2"]]["role"] == "active"
    assert client.post("/api/models/v99/activate").status_code == 404


def test_pages_served(client):
    assert client.get("/").status_code == 200
    assert client.get("/dashboard").status_code == 200
    assert "Predictive Keyboard" in client.get("/").text
