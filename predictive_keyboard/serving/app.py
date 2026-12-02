"""FastAPI prediction service.

Blueprint patterns implemented here:
- model versioning via the registry (control + candidate models)
- request micro-batching and an LRU prediction cache
- A/B testing + shadow deployments
- drift-aware monitoring endpoints and a retraining trigger
- static web UI (predictive keyboard) and live metrics dashboard
"""

from __future__ import annotations

import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import config
from ..features import FeatureStore
from ..model import PredictiveKeyboard
from ..monitoring.drift import DriftDetector
from ..monitoring.metrics import MetricsStore
from ..monitoring.retrain import RetrainController
from ..registry import ModelRegistry
from ..tokenizer import tokenize
from ..train import train as run_training
from .ab import Experiment, load_experiment, save_experiment
from .batching import MicroBatcher
from .cache import LRUCache

WEB_DIR = Path(__file__).resolve().parent.parent.parent / "web"


class SuggestResponse(BaseModel):
    context: str
    words: list[str]
    suggestions: list[dict]
    version: str
    arm: str = "control"
    cached: bool = False
    latency_ms: float = 0.0
    shadow: dict | None = None


class FeedbackRequest(BaseModel):
    context: str
    word: str
    version: str


class ExperimentUpdate(BaseModel):
    mode: str | None = None
    candidate_traffic: float | None = None
    candidate_version: str | None = None
    name: str | None = None


class Predictor:
    """Holds models + shared feature pipeline and answers batched requests."""

    def __init__(self) -> None:
        self.registry = ModelRegistry(config.REGISTRY_DIR)
        self.feature_store = FeatureStore.load(config.FEATURE_STORE_DIR)
        self.cache = LRUCache(config.CACHE_SIZE)
        self.metrics = MetricsStore()
        self.metrics.load(config.METRICS_PATH)
        self.experiment: Experiment = load_experiment(config.EXPERIMENT_PATH)
        self.drift = DriftDetector(
            self.feature_store.train_distribution,
            window_tokens=config.DRIFT_WINDOW,
            threshold=config.DRIFT_THRESHOLD,
        )
        self._models: dict[str, PredictiveKeyboard] = {}
        self._model_lock = threading.Lock()
        self.batcher = MicroBatcher(self._predict_batch, config.BATCH_WINDOW_MS, config.MAX_BATCH_SIZE)
        self.retrain = RetrainController(
            train_fn=self._train_new_version,
            drift=self.drift,
            metrics=self.metrics,
            experiment=self.experiment,
            experiment_path=config.EXPERIMENT_PATH,
            set_candidate_fn=self.registry.set_candidate,
            cooldown_seconds=config.RETRAIN_COOLDOWN_SECONDS,
        )
        # load active + candidate models up front
        for name in (self.registry.get_active_version(), self.registry.get_candidate_version()):
            if name:
                self._load_model(name)

    # ------------------------------------------------------------- models
    def _load_model(self, name: str) -> PredictiveKeyboard:
        with self._model_lock:
            if name not in self._models:
                self._models[name] = self.registry.load_model(name)
            return self._models[name]

    def refresh_models(self) -> None:
        for name in (self.registry.get_active_version(), self.registry.get_candidate_version()):
            if name:
                self._load_model(name)
        self.cache.clear()  # new model -> old predictions are stale

    def _train_new_version(self) -> dict:
        # fresh seed each retrain so the candidate is a genuinely new model;
        # share the registry instance so the new version is visible immediately
        return run_training(
            seed=int(time.time()) % (2**31),
            registry=self.registry,
            log=lambda *a, **k: self.metrics.record_event("train", " ".join(str(x) for x in a)),
        )

    # ------------------------------------------------------------- scoring
    def _predict_batch(self, items: list[dict]) -> list[list[dict]]:
        """items: [{version, ids, k}] -> per-item top-k [{word, prob}]"""
        by_version: dict[str, list[tuple[int, list[int], int]]] = {}
        for slot, item in enumerate(items):
            by_version.setdefault(item["version"], []).append((slot, item["ids"], item["k"]))
        results: list[list[dict] | None] = [None] * len(items)
        for version, entries in by_version.items():
            model = self._load_model(version)
            batch = torch.tensor([e[1] for e in entries], dtype=torch.long)
            top_idx, top_probs = model.predict_topk(batch, k=max(e[2] for e in entries))
            for row, (slot, _, k) in enumerate(entries):
                results[slot] = [
                    {"word": self.feature_store.decode(i), "prob": round(float(p), 4)}
                    for i, p in zip(top_idx[row, :k], top_probs[row, :k])
                ]
        return [r or [] for r in results]

    # ------------------------------------------------------------- request flow
    async def suggest(self, context: str, top_k: int = 3, request_id: str | None = None) -> dict:
        t0 = time.time()
        words = tokenize(context)
        ids = self.feature_store.context_features(context)
        self.drift.update(words[-config.CONTEXT_LENGTH :])
        self.metrics.record_drift(self.drift.js())

        key = request_id or f"{context}|{time.time_ns()}"  # unique unless caller pins it
        arm = self.experiment.assign(key)
        exp = self.experiment
        version = exp.candidate_version if (
            arm == "candidate" and exp.mode == "ab" and exp.candidate_version
        ) else (exp.control_version or self.registry.get_active_version())
        if version is None:
            raise HTTPException(status_code=503, detail="no active model registered")

        cache_key = f"{version}:{tuple(ids)}:{top_k}"
        hit, cached = self.cache.get(cache_key)
        if hit:
            suggestions = cached
        else:
            suggestions = await self.batcher.submit({"version": version, "ids": ids, "k": top_k})
            self.cache.put(cache_key, suggestions)

        shadow_info = None
        if exp.mode == "shadow" and exp.candidate_version and exp.candidate_version != version:
            cand = await self.batcher.submit({"version": exp.candidate_version, "ids": ids, "k": top_k})
            agree_top1 = bool(suggestions) and suggestions[0]["word"] == cand[0]["word"]
            overlap = len({s["word"] for s in suggestions} & {c["word"] for c in cand}) / max(len(suggestions), 1)
            self.metrics.record_shadow(agree_top1)
            shadow_info = {
                "version": exp.candidate_version,
                "top3": cand,
                "agree": agree_top1,
                "top3_overlap": round(overlap, 2),
            }

        latency = (time.time() - t0) * 1000
        self.metrics.record_suggestion(
            context=context,
            version=version,
            top3=suggestions,
            latency_ms=latency,
            cached=hit,
            arm=arm if exp.mode == "ab" else "control",
        )
        return {
            "context": context,
            "words": self.feature_store.context_words(context),
            "suggestions": suggestions,
            "version": version,
            "arm": arm if exp.mode == "ab" else "control",
            "cached": hit,
            "latency_ms": round(latency, 2),
            "shadow": shadow_info,
        }


predictor = Predictor()


def _upkeep_loop() -> None:
    """Persist metrics and (optionally) auto-retrain on drift."""
    while True:
        try:
            predictor.metrics.persist(config.METRICS_PATH)
            if config.AUTO_RETRAIN:
                predictor.retrain.maybe_auto_trigger()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_upkeep_loop, daemon=True, name="metrics-upkeep").start()
    predictor.metrics.record_event("system", "prediction service started")
    yield


app = FastAPI(title="Predictive Keyboard Model", version="1.0.0", lifespan=lifespan)


# ------------------------------------------------------------- endpoints
@app.get("/api/suggest")
async def suggest(context: str, top_k: int = config.TOP_K, request_id: str | None = None):
    if not context.strip():
        raise HTTPException(status_code=400, detail="context must not be empty")
    return await predictor.suggest(context, top_k=min(max(top_k, 1), 10), request_id=request_id)


@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    predictor.metrics.record_feedback(req.version, accepted=True)
    predictor.metrics.record_event("feedback", f"accepted '{req.word}' (context: ...{req.context[-30:]})")
    return {"ok": True}


@app.get("/api/metrics")
def metrics():
    snap = predictor.metrics.snapshot()
    snap["cache"] = predictor.cache.stats()
    snap["batching"] = predictor.batcher.stats()
    snap["drift"] = predictor.drift.snapshot()
    snap["experiment"] = predictor.experiment.__dict__
    snap["models"] = predictor.registry.status()
    snap["retrain"] = predictor.retrain.status()
    return snap


@app.get("/api/models")
def models():
    return predictor.registry.status()


@app.post("/api/models/{name}/activate")
def activate(name: str):
    try:
        predictor.registry.activate(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    if predictor.experiment.mode != "off":
        predictor.experiment.mode = "off"
        save_experiment(predictor.experiment, config.EXPERIMENT_PATH)
    predictor.refresh_models()
    predictor.metrics.record_event("model", f"activated model '{name}'")
    return {"ok": True, "active": name}


@app.post("/api/models/{name}/candidate")
def candidate(name: str):
    try:
        predictor.registry.set_candidate(name)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    predictor.refresh_models()
    predictor.metrics.record_event("model", f"set candidate model '{name}'")
    return {"ok": True, "candidate": name}


@app.get("/api/experiment")
def get_experiment():
    return predictor.experiment.__dict__


@app.post("/api/experiment")
def set_experiment(update: ExperimentUpdate):
    exp = predictor.experiment
    if update.name is not None:
        exp.name = update.name
    if update.mode is not None:
        if update.mode not in ("off", "ab", "shadow"):
            raise HTTPException(status_code=400, detail="mode must be off|ab|shadow")
        exp.mode = update.mode
    if update.candidate_traffic is not None:
        exp.candidate_traffic = min(max(update.candidate_traffic, 0.0), 1.0)
    if update.candidate_version is not None:
        try:
            predictor.registry.set_candidate(update.candidate_version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        exp.candidate_version = update.candidate_version
        predictor.refresh_models()
    if exp.control_version is None:
        exp.control_version = predictor.registry.get_active_version()
    save_experiment(exp, config.EXPERIMENT_PATH)
    predictor.metrics.record_event(
        "experiment",
        f"experiment updated: mode={exp.mode}, traffic={exp.candidate_traffic:.0%}, candidate={exp.candidate_version}",
    )
    return exp.__dict__


@app.post("/api/retrain")
def retrain():
    result = predictor.retrain.trigger("manual (API)")
    return result


@app.get("/api/retrain/status")
def retrain_status():
    return predictor.retrain.status()


@app.get("/api/drift")
def drift():
    return predictor.drift.snapshot()


@app.get("/api/health")
def health():
    return {"ok": True, "active_model": predictor.registry.get_active_version()}


# ------------------------------------------------------------- pages
@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/dashboard")
def dashboard():
    return FileResponse(WEB_DIR / "dashboard.html")


app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


def main() -> None:  # pragma: no cover - manual entrypoint
    import uvicorn

    uvicorn.run(app, host=config.HOST, port=config.PORT)


if __name__ == "__main__":  # pragma: no cover
    main()
