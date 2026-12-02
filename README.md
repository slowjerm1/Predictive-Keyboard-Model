# Predictive Keyboard Model

A production-style **LSTM next-word prediction system** — the predictive keyboard
from the PyTorch tutorial, wrapped in the ML infrastructure of the
*Machine Learning System Design Blueprint*: a shared feature store, a model
registry with versioning, a batched + cached prediction API, A/B testing with
shadow deployments, drift detection with a retraining loop, and a live metrics
dashboard.

```
   ┌────────────────┐   features   ┌────────────────┐
   │ Training       │─────────────▶│ Feature Store  │◀── identical feature
   │ Pipeline       │              │ (single source │    code path for train
   └──────┬─────────┘              │  of truth)     │    and inference
          │ model                  └──────┬─────────┘
          ▼                               │ features
   ┌────────────────┐   predict           ▼
   │ Model Registry │────────▶┌────────────────────┐     ┌──────────────┐
   │ (v1, v2, …)    │         │ Inference Service  │────▶│ Live Web UI  │
   └──────┬─────────┘         │ FastAPI · batching │     └──────────────┘
          │ candidate         │ · cache · A/B      │
          │                   └─────────┬──────────┘
          │       metrics               │ metrics + drift
          ▼                             ▼
   ┌────────────────┐         ┌────────────────────┐
   │ Retraining     │◀────────│ Monitoring         │──▶ /dashboard
   │ Loop (triggered│  drift  │ drift · latency ·  │
   │  by drift)     │         │ CTR · shadow agree │
   └────────────────┘         └────────────────────┘
```

## What's inside

| Blueprint component | Implementation |
|---|---|
| Feature store (single source of truth) | `predictive_keyboard/features.py` — one `FeatureStore` used by training *and* serving (prevents training/serving skew) |
| Training pipeline | `predictive_keyboard/train.py` + `dataset.py` — tokenize → vocab → sliding windows → LSTM (tutorial steps 1–5) |
| Model registry & versioning | `predictive_keyboard/registry.py` — immutable versions with metrics, `active` + `candidate` slots |
| Prediction API with batching | `predictive_keyboard/serving/batching.py` — concurrent requests merged into one forward pass |
| Intelligent caching | `predictive_keyboard/serving/cache.py` — LRU cache of popular contexts |
| A/B testing | `predictive_keyboard/serving/ab.py` — deterministic hashed traffic splits between model versions |
| Shadow deployments | run the candidate model silently alongside control and measure top-3 agreement before promotion |
| Drift detection | `predictive_keyboard/monitoring/drift.py` — Jensen-Shannon divergence between live and training word distributions (bounded, support-robust) |
| Retraining loop | `predictive_keyboard/monitoring/retrain.py` — drift/manual trigger → train → register candidate → shadow |
| Live dashboard | `web/dashboard.html` — requests, latency percentiles, cache hit rate, drift gauge, A/B CTR, loss curves |

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# one-shot demo: download data -> train v1 -> train candidate v2 -> serve
bash scripts/run_demo.sh
```

Then open:

- **Predictive keyboard UI** — http://localhost:8000/ — type a sentence, click a suggestion to insert it
- **Live ML dashboard** — http://localhost:8000/dashboard — metrics, A/B controls, retrain trigger
- **API docs** — http://localhost:8000/docs

Individual steps:

```bash
python scripts/download_data.py            # fetch the Sherlock Holmes corpus
.venv/bin/python -m predictive_keyboard.cli prepare   # tokenize + feature store
.venv/bin/python -m predictive_keyboard.cli train     # train + register v1
.venv/bin/python -m predictive_keyboard.cli retrain   # train + register candidate
.venv/bin/python -m predictive_keyboard.cli serve     # API + web UI (port 8000)
.venv/bin/python -m predictive_keyboard.cli suggest   # interactive CLI suggestions
```

## The model

The architecture is exactly the tutorial's: `Embedding(64) → LSTM(128) → Linear(vocab)`
predicting the next word from the previous 3 (lowercased) words.

Training is where the tutorial's loop needed help — its loss *rose* every epoch
(lr 0.005, batch size 1). This pipeline uses mini-batches (256), Adam(2e-3),
gradient clipping and a held-out validation split. A run over the full
*Adventures of Sherlock Holmes* corpus (≈128k tokens, 7.9k vocab) takes ~2 min
per epoch-set on 2 CPU cores and reaches **~35% top-3 accuracy** on held-out
data:

```
epoch 1/6  train_loss 5.74  val_loss 5.26  top3_acc 0.302
...
epoch 6/6  train_loss 3.79  val_loss 4.98  top3_acc 0.352

"so , are we really at"   -> least, the, present
"holmes looked at the"    -> door, time, other
```

## API surface

| Endpoint | Description |
|---|---|
| `GET /api/suggest?context=...&top_k=3` | top-3 next words + serving version, arm, latency, cache status |
| `POST /api/feedback` | record an accepted suggestion (feeds A/B CTR) |
| `GET /api/metrics` | full dashboard snapshot (requests, latency, cache, drift, A/B, events) |
| `GET /api/models` · `POST /api/models/{v}/activate` · `/candidate` | registry control |
| `GET/POST /api/experiment` | A/B / shadow experiment config (`mode`, `candidate_traffic`, `candidate_version`) |
| `POST /api/retrain` · `GET /api/retrain/status` | trigger / watch the retraining loop |
| `GET /api/drift` · `/api/health` | drift gauge, health probe |

A/B routing is deterministic (md5 of `request_id` → traffic bucket), so a user
stays in the same arm across requests. In `shadow` mode users always get the
control model while the candidate predicts in the background; the dashboard
reports top-3 agreement.

## Testing

```bash
.venv/bin/python -m pytest tests/ -q
```

The suite covers tokenization (incl. Treebank-style contractions), the feature
store round-trip, sliding-window datasets, the LSTM, the registry lifecycle,
drift math, LRU/micro-batching, the retraining controller, and the full serving
flow (cache hits, A/B routing, shadow mode, feedback, pages).

## Project structure

```
predictive_keyboard/
  tokenizer.py        regex word tokenizer (word_tokenize-compatible, no downloads)
  features.py         FeatureStore — shared train/serve feature pipeline
  dataset.py          sliding-window sequences + loaders
  model.py            LSTM (tutorial architecture)
  train.py            training + evaluation + registration
  registry.py         model registry (versions, active/candidate)
  cli.py              prepare / train / evaluate / suggest / retrain / serve
  serving/            FastAPI app, micro-batcher, LRU cache, A/B + shadow
  monitoring/         metrics store, KL drift detector, retraining loop
web/                  keyboard UI + live dashboard (vanilla JS, no CDN)
scripts/              corpus download + end-to-end demo
tests/                pytest suite
data/                 Sherlock Holmes corpus (public domain)
```

## Notes

- **Corpus**: *The Adventures of Sherlock Holmes* (Arthur Conan Doyle, public
  domain), the same `sherlock-holm.es/stories/plain-text/advs.txt` the original
  tutorial trains on. `scripts/download_data.py` fetches it from the source or
  a GitHub mirror.
- **Tokenizer**: a Treebank-style regex tokenizer (`don't → do + n't`) that
  matches `nltk.word_tokenize` output for this corpus but needs no punkt data
  downloads — identical behaviour in training and serving.
- **Artifacts** (models, feature store, metrics) live in `artifacts/` and are
  gitignored; everything is rebuilt from `data/` via the CLI.
