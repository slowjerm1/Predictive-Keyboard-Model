<div align="center">

# Predictive Keyboard Model

**A production-style LSTM next-word prediction system: from raw text to shadow deployments.**

![Tests](https://img.shields.io/badge/tests-41%20passed-brightgreen)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)

<img src="docs/images/keyboard.png" alt="Predictive keyboard web UI showing top-3 next-word suggestions for the phrase 'so, are we really at'" width="820">

</div>

---

Type a few words, and the model suggests the next three, just like a smartphone keyboard. But this
repository is more than a model: it wraps the classic **PyTorch LSTM tutorial** in the production
infrastructure described in the *Machine Learning System Design Blueprint*: a shared feature
store, a model registry, batched and cached serving, A/B testing, shadow deployments, drift
detection with a retraining loop, and a live metrics dashboard.

> *"The model is just 5% of the system. The real challenge? Building the infrastructure that
> keeps it alive."* That is exactly what this project demonstrates.

## Table of contents

- [Architecture](#architecture)
- [Features at a glance](#features-at-a-glance)
- [Quick start](#quick-start)
- [The model](#the-model)
- [Inside the ML system](#inside-the-ml-system)
- [Live dashboard](#live-dashboard)
- [API reference](#api-reference)
- [CLI](#cli)
- [Testing](#testing)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Dataset and credits](#dataset-and-credits)

## Architecture

```mermaid
flowchart TB
    subgraph offline["Offline: training pipeline"]
        corpus[("Sherlock Holmes corpus<br/>(about 128K tokens)")]
        prep["Tokenize and sliding windows<br/>(3 context words → next word)"]
        registry[("Model Registry<br/>v1 · v2 · v3 · v4")]
        corpus --> prep
    end

    subgraph fs["Feature Store: single source of truth"]
        fstore["Vocabulary, encoding,<br/>training distribution"]
    end

    subgraph online["Online: inference service"]
        ui["Web keyboard UI"]
        api["FastAPI /api/suggest"]
        batch["Micro-batcher"]
        cache["LRU prediction cache"]
        ab["A/B and shadow router"]
        serve["LSTM forward pass"]
        api --> cache
        api --> ab
        api --> batch --> serve
    end

    subgraph mon["Monitoring and learning"]
        metrics["Metrics store<br/>latency · CTR · volume"]
        drift["Drift detector<br/>(Jensen-Shannon)"]
        retrain["Retraining loop"]
    end

    prep --> fstore
    prep --> registry
    fstore --> api
    registry --> serve
    ui --> api
    serve --> metrics
    api --> drift
    drift -- "drift > threshold" --> retrain
    retrain -- "new candidate version" --> registry
    metrics --> dash["Live dashboard"]
```

The **continuous learning loop** that ties monitoring back to training:

```mermaid
flowchart LR
    A["Data collection<br/>(live traffic)"] --> B["Feature engineering<br/>(shared Feature Store)"]
    B --> C["Model training"]
    C --> D["Shadow deployment"]
    D --> E["A/B test"]
    E --> F["Promote and monitor"]
    F -- "drift detected" --> C
```

## Features at a glance

| Blueprint component | What this repo does | Where |
|---|---|---|
| **Feature store** | One `FeatureStore` class converts text → features for training *and* serving, eliminating training/serving skew | `predictive_keyboard/features.py` |
| **Training pipeline** | Tokenize → vocabulary → sliding windows → LSTM, with batching, gradient clipping, validation split | `train.py`, `dataset.py` |
| **Model registry** | Immutable versions with metrics and history; `active` and `candidate` slots; disk manifest as source of truth | `registry.py` |
| **Request batching** | Concurrent requests merged into one forward pass (micro-batching) | `serving/batching.py` |
| **Intelligent caching** | LRU cache of popular contexts, often with sub-millisecond responses | `serving/cache.py` |
| **A/B testing** | Deterministic hashed traffic splits between model versions, CTR tracking | `serving/ab.py` |
| **Shadow deployments** | Candidate predicts alongside control; top-1 agreement measured before any user impact | `serving/app.py` |
| **Drift detection** | Jensen-Shannon divergence between live and training word distributions | `monitoring/drift.py` |
| **Retraining loop** | Drift/manual trigger → train → register candidate → auto-shadow, with cooldown | `monitoring/retrain.py` |
| **Live dashboard** | Requests, latency percentiles, cache hit rate, drift gauge, A/B CTR, loss curves, registry | `web/dashboard.html` |

## Quick start

```bash
# 1. environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. one-shot demo: download data → train v1 → train candidate v4 → serve
bash scripts/run_demo.sh
```

Then open:

| Page | URL | What you get |
|---|---|---|
| **Keyboard** | <http://localhost:8000/> | Type a sentence, click suggestions to insert them |
| **Dashboard** | <http://localhost:8000/dashboard> | Live metrics, A/B controls, retrain trigger |
| **API docs** | <http://localhost:8000/docs> | Interactive OpenAPI documentation |

Prefer to run the steps individually?

```bash
python scripts/download_data.py                                  # fetch corpus
.venv/bin/python -m predictive_keyboard.cli prepare              # tokenize and build the feature store
.venv/bin/python -m predictive_keyboard.cli train                # train and register v1
.venv/bin/python -m predictive_keyboard.cli retrain              # train and register a candidate
.venv/bin/python -m predictive_keyboard.cli serve                # API and web UI on port 8000
.venv/bin/python -m predictive_keyboard.cli suggest              # interactive CLI suggestions
```

## The model

The architecture is the tutorial's, unchanged: `Embedding(64) → LSTM(128) → Linear(vocab)`,
predicting the next word from the previous **three** lowercased words (1.6M parameters).

What *did* change is the training loop. The original tutorial loop diverges: its loss rises
every epoch (batch size 1 and a learning rate of 0.005). This pipeline uses mini-batches (256),
Adam (2e-3), gradient clipping and a held-out validation split. Training the full corpus takes
about 2 minutes per run on 2 CPU cores:

| Epoch | Train loss | Val. loss | Top-3 accuracy |
|------:|-----------:|----------:|---------------:|
| 1 | 5.74 | 5.26 | 30.2% |
| 2 | 4.91 | 5.01 | 32.9% |
| 3 | 4.55 | 4.93 | 34.5% |
| 4 | 4.27 | 4.91 | 35.0% |
| 5 | 4.02 | 4.93 | 35.2% |
| 6 | 3.79 | **4.98** | **35.2%** |

Top-3 predictions (from the live service, model v1):

| Prompt | Suggestions |
|---|---|
| `so, are we really at` | **least** (14.4%) · **the** (9.8%) · **present** (3.8%) |
| `holmes looked at the` | **door** (9.7%) · **time** (5.1%) · **other** (3.6%) |
| `i have a very` | **good** (6.6%) · **strong** (4.3%) · **careful** (4.3%) |
| `it is a little` | **man** (2.6%) · **thing** (2.6%) · **more** (2.6%) |

## Inside the ML system

### Feature store: no training/serving skew

`FeatureStore` owns the vocabulary, the encoding and the token distribution. Training and
inference both call `context_features(text)`, so the model at serving time sees *exactly* what
it saw during training: the fix Amazon adopted after feature drift cost them accuracy.

### Model registry and versioning

Every training run lands as an immutable version (`artifacts/registry/vN/`) with its metrics,
hyperparameters and per-epoch history. The registry keeps two pointers:

- **active**: the version serving users;
- **candidate**: the version under evaluation in shadow/A-B mode.

The on-disk manifest is the source of truth (registry instances re-sync on every operation), so
training jobs running in other threads or processes never leave serving with stale state.

### Serving: batching and caching

Two classic "beyond REST" patterns from the blueprint:

- **Micro-batching**: requests arriving within 20 ms of each other are merged into a single
  forward pass (up to 64 at a time), amortizing framework overhead under load.
- **LRU cache**: repeated contexts skip the model entirely (cache hits show as *hit* in the
  dashboard's prediction log and often respond in under 5 ms).

### A/B testing and shadow deployments

The system supports the full risk-reduction ladder before any model reaches users:

1. **Shadow mode**: the candidate predicts on every request *alongside* the control model, but
   users only ever see control output. The dashboard tracks top-1 agreement (v1 vs. freshly
   retrained v4: about 67% on live traffic).
2. **A/B mode**: a hashed, deterministic share of traffic (`candidate_traffic`, e.g., 30%) is
   served by the candidate. Each accepted suggestion feeds the per-version **CTR** so the two
   models can be compared on real engagement.
3. **Promotion**: when you're convinced, `POST /api/models/{version}/activate` (or the
   dashboard button) makes the candidate the active model.

A/B assignment hashes `request_id`, so a user stays in the same arm across requests.

### Drift detection and retraining

Live word statistics are compared against the training distribution using **Jensen-Shannon
divergence**, bounded in $[0, \ln 2]$ and robust to support mismatch (raw KL divergence
explodes when the live window hasn't yet observed a rare training word, as we learned the
hard way; see `monitoring/drift.py` for the full reasoning).

When JS divergence crosses the threshold (default `0.35`), the retraining loop, or a click on
**Trigger retrain**, trains a fresh model and registers it as the experiment's candidate:

```
POST /api/retrain            →  {"started": true, "reason": "manual (API)"}
GET  /api/retrain/status     →  {"running": false,
                                 "last_result": {"ok": true, "version": "v4", "seconds": 124.7}}
```

## Live dashboard

<p align="center">
  <img src="docs/images/dashboard.png" alt="Live ML dashboard showing request volume, latency percentiles, cache hit rate, drift gauge, A/B comparison, validation loss curves, model registry and recent predictions" width="760">
</p>

Everything the blueprint demands from "a live dashboard tracking all metrics", in one page:

- **Stat cards**: total requests, latency p50/p95, cache hit rate, drift score with threshold
  state, active model and candidate, experiment mode and traffic split.
- **Requests per minute** and **average latency per minute**: volume and performance over time.
- **Drift chart**: Jensen-Shannon divergence against the training distribution, with the
  retraining threshold drawn as a red line.
- **A/B comparison**: requests vs. accepted suggestions per model version.
- **Validation loss**: training curves for every registered version, straight from the registry.
- **Experiment control**: switch between `Off`, `Shadow` and `A/B`, set candidate traffic, or
  trigger a retrain without leaving the page.
- **Model registry and prediction log**: every version with its metrics, and a live feed of
  predictions showing context, top-3 suggestions, serving version, arm, latency and cache state.

## API reference

| Endpoint | Description |
|---|---|
| `GET /api/suggest?context=…&top_k=3` | Top-3 next words with serving version, arm, latency, cache status and shadow comparison |
| `POST /api/feedback` | Record an accepted suggestion (feeds per-version CTR) |
| `GET /api/metrics` | Full dashboard snapshot: requests, latency, cache, batching, drift, A/B, events |
| `GET /api/models` | Registry listing with roles and metrics |
| `POST /api/models/{v}/activate` | Promote a version to active |
| `POST /api/models/{v}/candidate` | Set the experiment candidate |
| `GET/POST /api/experiment` | Read/update experiment: `mode` (off·shadow·ab), `candidate_traffic`, `candidate_version` |
| `POST /api/retrain` | Trigger the retraining loop (respects cooldown) |
| `GET /api/retrain/status` | Retrain progress and history |
| `GET /api/drift` | Current drift score, threshold and window size |
| `GET /api/health` | Liveness probe and active model |

Example:

```bash
$ curl "http://localhost:8000/api/suggest?context=holmes%20looked%20at%20the"
{
  "context": "holmes looked at the",
  "words": ["looked", "at", "the"],
  "suggestions": [
    {"word": "door",  "prob": 0.0970},
    {"word": "time",  "prob": 0.0515},
    {"word": "other", "prob": 0.0362}
  ],
  "version": "v1", "arm": "control", "cached": false, "latency_ms": 24.6
}
```

## CLI

```bash
.venv/bin/python -m predictive_keyboard.cli prepare    # tokenize corpus → feature store
.venv/bin/python -m predictive_keyboard.cli train      # train and register (options: --epochs --lr --version)
.venv/bin/python -m predictive_keyboard.cli evaluate   # held-out metrics for a registered version
.venv/bin/python -m predictive_keyboard.cli suggest    # interactive top-k suggestions in the terminal
.venv/bin/python -m predictive_keyboard.cli retrain    # train with a fresh seed → register as candidate
.venv/bin/python -m predictive_keyboard.cli serve      # run the API and web UI (--host --port)
```

## Testing

The suite has **41 tests**: 31 unit tests and 10 system tests. Install the dependencies first
(see [Quick start](#quick-start)); no trained model or downloaded data is needed, because the
tests train tiny models on a built-in corpus inside a temporary directory.

| Suite | Tests | Command |
|---|---:|---|
| **Unit** | 31 | `.venv/bin/python -m pytest tests/ -q --ignore=tests/test_serving.py` |
| **System** | 10 | `.venv/bin/python -m pytest tests/test_serving.py -q` |
| **All** | 41 | `.venv/bin/python -m pytest tests/ -q` |

### Unit tests

```bash
.venv/bin/python -m pytest tests/ -q --ignore=tests/test_serving.py
# 31 passed
```

Each component is tested in isolation:

- **Tokenizer**: Treebank-style contractions (`don't → do + n't`), punctuation, numbers, quotes.
- **Feature store**: vocabulary ranking, encode/decode and save/load round-trips, OOV handling.
- **Dataset**: sliding windows, tensor shapes, train/validation split and loaders.
- **Model**: forward pass, top-k inference, checkpoint round-trip.
- **Registry**: version lifecycle and stale multi-writer sync.
- **Drift**: Jensen-Shannon boundedness, unseen words, window eviction.
- **Caching and batching**: LRU eviction, micro-batch grouping and splitting.
- **Retraining**: candidate takeover, shadow start, failure reporting, cooldown.

### System tests

```bash
.venv/bin/python -m pytest tests/test_serving.py -q
# 10 passed
```

These run the full serving stack (FastAPI app, registry, feature store, cache, batcher, A/B
router and metrics) in-process with two trained model versions. They cover health checks,
top-3 suggestions, input validation, cache hits, feedback and CTR, the metrics snapshot,
deterministic A/B routing, shadow mode, model promotion, and serving the web pages.

### Live smoke test

To check a real running server end to end, start it in one terminal and query it from another:

```bash
# terminal 1: train v1 and serve
.venv/bin/python -m predictive_keyboard.cli train
.venv/bin/python -m predictive_keyboard.cli serve

# terminal 2: query the live API
curl http://localhost:8000/api/health
curl "http://localhost:8000/api/suggest?context=holmes%20looked%20at%20the"
```

### Useful pytest options

```bash
.venv/bin/python -m pytest tests/test_drift.py -v                  # one file, verbose
.venv/bin/python -m pytest tests/ -k "cache or batch" -q           # tests matching a keyword
.venv/bin/python -m pytest tests/ -x -q                            # stop at the first failure
```

## Configuration

Every knob is an environment variable (see `predictive_keyboard/config.py`):

| Variable | Default | Purpose |
|---|---|---|
| `PK_DATA_PATH` | `data/sherlock-holm.es_stories_plain-text_advs.txt` | Training corpus |
| `PK_EPOCHS` / `PK_BATCH_SIZE` / `PK_LR` | `6` / `256` / `0.002` | Training hyperparameters |
| `PK_EMBED_DIM` / `PK_HIDDEN_DIM` | `64` / `128` | Model dimensions |
| `PK_PORT` / `PK_HOST` | `8000` / `0.0.0.0` | Serving address |
| `PK_CACHE_SIZE` | `2048` | LRU prediction cache entries |
| `PK_BATCH_WINDOW_MS` / `PK_MAX_BATCH` | `20` / `64` | Micro-batching window and batch cap |
| `PK_DRIFT_THRESHOLD` / `PK_DRIFT_WINDOW` | `0.35` / `4000` | Drift alert threshold and window size (tokens) |
| `PK_RETRAIN_COOLDOWN` | `300` | Minimum seconds between retrains |
| `PK_AUTO_RETRAIN` | `0` | Set to `1` to retrain automatically when drift exceeds the threshold |

## Project structure

```
predictive_keyboard/
├── tokenizer.py        Treebank-style regex tokenizer (word_tokenize-compatible, no downloads)
├── features.py         FeatureStore (shared train/serve feature pipeline)
├── dataset.py          Sliding-window sequences and data loaders
├── model.py            LSTM (tutorial architecture) and top-k inference
├── train.py            Training, evaluation, registration
├── registry.py         Model registry (versions, active/candidate pointers)
├── cli.py              prepare · train · evaluate · suggest · retrain · serve
├── serving/
│   ├── app.py          FastAPI app (suggest, feedback, metrics, experiment, retrain)
│   ├── batching.py     Request micro-batcher
│   ├── cache.py        LRU prediction cache
│   └── ab.py           A/B and shadow experiment control
└── monitoring/
    ├── metrics.py      Metrics store (timelines, percentiles, events)
    ├── drift.py        Jensen-Shannon drift detector
    └── retrain.py      Continuous learning loop
web/                    Keyboard UI and live dashboard (vanilla JS, zero CDN dependencies)
scripts/                Corpus download and end-to-end demo
tests/                  Pytest suite (31 unit + 10 system tests)
data/                   Sherlock Holmes corpus (public domain)
docs/images/            README screenshots (real captures of the running app)
```

## Dataset and credits

- **Corpus**: *The Adventures of Sherlock Holmes* by Arthur Conan Doyle (public domain). This
  is the same `sherlock-holm.es/stories/plain-text/advs.txt` file the original tutorial trains
  on: about 128K tokens and a 7.9K-word vocabulary. The corpus is committed to this repository,
  and `scripts/download_data.py` can re-fetch it from the original source or a GitHub mirror, so
  training is reproducible offline.
- **Model and system design**: inspired by the PyTorch predictive-keyboard tutorial and the
  *Machine Learning System Design Blueprint* (feature stores, model serving, online/offline
  architecture, drift-triggered retraining, and shadow deployments).
- **Tokenizer**: a Treebank-style regex tokenizer that matches `nltk.word_tokenize` for this
  corpus without requiring Punkt data downloads (identical behavior in training and serving).
