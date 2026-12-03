# Predictive Keyboard: Application Walkthrough and User Guide

This document contains two parts, written as dissertation appendices:

- **Appendix I: Application Walkthrough.** Annotated screenshots of every view, from raw text to retraining.
- **Appendix J: User Guide.** Step-by-step instructions to install, run and use the system.

All screenshots are real captures of the running application. Numbered red callouts are explained under each figure.

## Contents

- [Appendix I: Application Walkthrough](#appendix-i-application-walkthrough)
  - [I.1 From raw text to a trained model](#i1-from-raw-text-to-a-trained-model)
  - [I.2 The predictive keyboard (end-user view)](#i2-the-predictive-keyboard-end-user-view)
  - [I.3 The live dashboard (operator view)](#i3-the-live-dashboard-operator-view)
  - [I.4 Detecting drift and retraining](#i4-detecting-drift-and-retraining)
  - [I.5 The REST API](#i5-the-rest-api)
- [Appendix J: User Guide](#appendix-j-user-guide)
  - [J.1 What the application is](#j1-what-the-application-is)
  - [J.2 Requirements](#j2-requirements)
  - [J.3 Installation](#j3-installation)
  - [J.4 Prepare the data and train the models](#j4-prepare-the-data-and-train-the-models)
  - [J.5 Start the service](#j5-start-the-service)
  - [J.6 Using the keyboard](#j6-using-the-keyboard)
  - [J.7 Reading the dashboard](#j7-reading-the-dashboard)
  - [J.8 Running an experiment: shadow, A/B, promote](#j8-running-an-experiment-shadow-ab-promote)
  - [J.9 Monitoring drift and retraining](#j9-monitoring-drift-and-retraining)
  - [J.10 Using the REST API](#j10-using-the-rest-api)
  - [J.11 Configuration](#j11-configuration)
  - [J.12 Troubleshooting](#j12-troubleshooting)

---

## Appendix I: Application Walkthrough

### I.1 From raw text to a trained model

The pipeline starts with a plain-text novel and ends with versioned models in the registry. Every figure in this section is a real capture of the commands in Appendix J being run.

<img src="images/guide/01-raw-corpus.png" alt="Figure I.1: The raw training corpus" width="900">

**Figure I.1: The raw training corpus.** The input is the public-domain text of The Adventures of Sherlock Holmes (about 128,000 tokens). There is no labelling step: each word is the label for the three words before it, so raw prose is enough to train the model.

<img src="images/guide/02-prepare.png" alt="Figure I.2: Building the feature store (cli prepare)" width="900">

**Figure I.2: Building the feature store (cli prepare).** The prepare command tokenises the corpus and builds the shared feature store: a 7,917-word vocabulary, the encoding tables and the training word distribution. The same store is loaded at serving time, so training and inference encode text identically (no training/serving skew). The distribution is later used for drift detection.

<img src="images/guide/03-train.png" alt="Figure I.3: Training and registering the first model (cli train)" width="900">

**Figure I.3: Training and registering the first model (cli train).** The train command builds sliding windows (3 context words → next word), splits off a validation set and trains the LSTM for six epochs. Each line shows training loss, validation loss and top-3 accuracy, which rises from 30.2% to 35.2%. The run ends with sample predictions and registers the model as immutable version v1.

<img src="images/guide/04-retrain.png" alt="Figure I.4: Training a candidate model (cli retrain)" width="900">

**Figure I.4: Training a candidate model (cli retrain).** Retrain trains a second model with a fresh random seed and registers it as the candidate (here v3). The candidate is never shown to users until it has been evaluated in shadow or A/B mode.

<img src="images/guide/05-cli-suggest.png" alt="Figure I.5: Interactive suggestions in the terminal (cli suggest)" width="900">

**Figure I.5: Interactive suggestions in the terminal (cli suggest).** Before starting the web service, a developer can query the active model directly. Each prompt returns the three most likely next words with their probabilities.

<img src="images/guide/06-serve.png" alt="Figure I.6: Starting the prediction service (cli serve)" width="900">

**Figure I.6: Starting the prediction service (cli serve).** The serve command starts the FastAPI application on port 8000. It hosts the keyboard, the dashboard and the REST API from a single process.

### I.2 The predictive keyboard (end-user view)

Open http://localhost:8000/. This is the view an end user sees: a text box that suggests the next word, like a smartphone keyboard.

<img src="images/guide/07-keyboard-overview.png" alt="Figure I.7: Keyboard overview" width="900">

**Figure I.7: Keyboard overview.** The user types in the text box and the model suggests the next word after each pause in typing.

1. Text box: type any sentence. Suggestions refresh 250 ms after you stop typing.
2. Suggestion chips: the top-3 next words and their probabilities. Click one to insert it.
3. Model: the registry version that served this request (v1).
4. Arm: control or candidate. Shows which side of an experiment served the request.
5. Latency: server-side time for this request.
6. Cache: hit means the answer came from the LRU cache without running the model.
7. Drift: current Jensen-Shannon score and whether it is above the alert threshold (0.35).
8. Link to the live dashboard.
9. Short explanation of how a request flows through the system.

<img src="images/guide/08-keyboard-accept.png" alt="Figure I.8: Accepting a suggestion" width="900">

**Figure I.8: Accepting a suggestion.** Clicking “least” appended it to the text (1), and the model immediately suggested the next word (2). Every click is sent to /api/feedback and counts as an accepted suggestion in the click-through rate (CTR) used to compare models.

1. Accepted word inserted into the text.
2. New suggestions for the extended context.

<img src="images/guide/09-keyboard-cache-hit.png" alt="Figure I.9: Cache hit on a repeated context" width="900">

**Figure I.9: Cache hit on a repeated context.** When a context has been seen before, the answer comes from the LRU cache: the badge shows hit (2) and latency drops to a few milliseconds (1), compared with roughly 25 ms when the LSTM runs.

1. Latency of a cached response.
2. Cache status: hit.

<img src="images/guide/10-keyboard-shadow.png" alt="Figure I.10: Shadow mode as seen by the user" width="900">

**Figure I.10: Shadow mode as seen by the user.** With the experiment in Shadow mode, the user still sees only the control model's suggestions (1). The badge (2) reveals that candidate v3 also predicted on the same request (“me, us, suspecting”), so the two models can be compared without any user impact.

1. Suggestions from the control model (v1), which is what the user sees.
2. Arm badge showing the shadow candidate's (v3) hidden predictions.

### I.3 The live dashboard (operator view)

Open http://localhost:8000/dashboard. The dashboard refreshes every two seconds from /api/metrics and is where an operator monitors the system and controls experiments.

<img src="images/guide/11-dashboard-full.png" alt="Figure I.11: Full dashboard" width="900">

**Figure I.11: Full dashboard.** The whole page during an A/B experiment: summary cards, traffic and latency charts, drift, A/B comparison, validation loss, experiment controls, model registry and a live log of predictions. The following figures zoom into each panel.

<img src="images/guide/12-dashboard-stats.png" alt="Figure I.12: Summary cards" width="900">

**Figure I.12: Summary cards.** Six headline numbers for the running service.

1. Total requests since start-up, uptime and error count.
2. Latency percentiles: p50 (typical request) and p95 (slowest 5%), with mean and p99 below.
3. Cache hit rate: share of requests answered from the cache.
4. Drift: Jensen-Shannon divergence of live words against the training distribution, with the threshold state.
5. Active model that serves users, and the current candidate.
6. Experiment mode (Off, Shadow or A/B), traffic split, and shadow top-1 agreement (59%).

<img src="images/guide/13-dashboard-traffic.png" alt="Figure I.13: Requests and latency per minute" width="900">

**Figure I.13: Requests and latency per minute.** Request volume (left) and mean latency (right) per minute. The first point on the left is the warm-up burst used to fill the drift window; latency stays around 20–30 ms, falling as the cache warms up.

<img src="images/guide/14-dashboard-drift-ab.png" alt="Figure I.14: Drift and A/B comparison under normal traffic" width="900">

**Figure I.14: Drift and A/B comparison under normal traffic.** Left: the drift score (green) against the retraining threshold (red dashed line). It starts high while the live window is almost empty, then settles near 0.12 once in-domain traffic fills it. Right: requests (blue) and accepted suggestions (green) per model version. v1 has more requests because it served all traffic before the experiment started and 70% of it afterwards.

<img src="images/guide/15-dashboard-loss-control.png" alt="Figure I.15: Validation loss and experiment control" width="900">

**Figure I.15: Validation loss and experiment control.** The left panel shows how every registered model trained; the right panel is where the operator acts.

1. Validation loss per epoch for every registered version, read from the registry.
2. Mode: Off (control only), Shadow, or A/B.
3. Candidate traffic: share of users routed to the candidate in A/B mode.
4. Apply: saves the experiment settings.
5. Trigger retrain: trains a new candidate in the background.
6. Retrain status: Idle, in progress, or the result of the last run.
7. Recent system events: feedback, experiment changes, training progress and model changes.

<img src="images/guide/18-dashboard-registry.png" alt="Figure I.16: Model registry" width="900">

**Figure I.16: Model registry.** Every trained version with its metrics and role.

1. Role: active (serves users), candidate (under evaluation) or archived.
2. Held-out top-3 accuracy, recorded at registration time.
3. Actions: Activate promotes a version to production; Make candidate selects it for evaluation.

<img src="images/guide/19-dashboard-predictions.png" alt="Figure I.17: Recent predictions log" width="900">

**Figure I.17: Recent predictions log.** A live feed of the most recent requests, useful for spot-checking quality.

1. The context the user typed.
2. The three words suggested.
3. Which arm served it (control or candidate) during the A/B test.
4. Whether the response came from the cache.

### I.4 Detecting drift and retraining

To demonstrate monitoring, modern-language traffic (for example “please refresh the browser”) was sent to the service. These words are rare or absent in a Victorian novel, so the live distribution moves away from the training distribution.

<img src="images/guide/16-keyboard-drifted.png" alt="Figure I.18: Out-of-domain input on the keyboard" width="900">

**Figure I.18: Out-of-domain input on the keyboard.** For “please refresh the browser” the model can only offer generic Victorian words such as “door” (1). The drift badge (2) has turned red: the score is 0.49, above the 0.35 threshold.

1. Low-confidence suggestions for out-of-domain text.
2. Drift badge in the DRIFTED state.

<img src="images/guide/17-dashboard-drift-alert.png" alt="Figure I.19: Drift chart crossing the threshold" width="900">

**Figure I.19: Drift chart crossing the threshold.** The drift line rises from about 0.12 to about 0.47, crossing the red threshold line. The A/B panel (right) shows the experiment continuing to collect requests and accepts for both versions.

<img src="images/guide/17b-dashboard-drift-card.png" alt="Figure I.20: Drift alert card" width="900">

**Figure I.20: Drift alert card.** The drift card (1) turns red and recommends retraining. With PK_AUTO_RETRAIN=1 the service would start retraining automatically; here the operator triggers it manually.

1. Drift score above the threshold.

<img src="images/guide/20a-retrain-running.png" alt="Figure I.21: Retraining in progress" width="900">

**Figure I.21: Retraining in progress.** After clicking Trigger retrain, the status reads “Retraining in progress…” (1) and per-epoch training progress is streamed into the event log (2), while the service keeps answering requests.

1. Retrain status.
2. Newest event.

<img src="images/guide/20b-retrain-done.png" alt="Figure I.22: Retraining finished" width="900">

**Figure I.22: Retraining finished.** The status shows the result and duration of the run (1). The event log (2) records each epoch and the registration of the new version.

1. Result of the last retrain.
2. Training events.

<img src="images/guide/20c-registry-after-retrain.png" alt="Figure I.23: Registry after retraining" width="900">

**Figure I.23: Registry after retraining.** The new version appears in the registry as the candidate, ready to be evaluated in Shadow or A/B mode and promoted with Activate.

<img src="images/guide/20d-dashboard-full-final.png" alt="Figure I.24: Dashboard after the full cycle" width="900">

**Figure I.24: Dashboard after the full cycle.** The complete loop on one page: normal traffic, an A/B test, a drift alert, and a retrained candidate in the registry.

### I.5 The REST API

Everything the web pages do goes through a documented REST API, so other applications can integrate the model.

<img src="images/guide/21-curl-suggest.png" alt="Figure I.25: Calling the API from the terminal" width="900">

**Figure I.25: Calling the API from the terminal.** A GET request to /api/suggest returns the suggestions with their probabilities, the model version, the experiment arm, the cache status and the latency.

<img src="images/guide/22-api-docs.png" alt="Figure I.26: Interactive API documentation (/docs)" width="900">

**Figure I.26: Interactive API documentation (/docs).** FastAPI generates OpenAPI documentation for every endpoint automatically.

<img src="images/guide/23-api-try-it.png" alt="Figure I.27: Trying an endpoint from the documentation" width="900">

**Figure I.27: Trying an endpoint from the documentation.** Any endpoint can be executed from the browser.

1. Enter the context.
2. Click Execute.
3. The JSON response from the live service.

---

## Appendix J: User Guide

This guide explains how to install, run and use the Predictive Keyboard system. Figure numbers refer to Appendix I.

### J.1 What the application is

The Predictive Keyboard suggests the next word as you type, like a smartphone keyboard. Behind it is a small machine-learning platform: an LSTM model trained on The Adventures of Sherlock Holmes, a model registry, a REST API with batching and caching, A/B and shadow experiments, drift detection and a retraining loop, all visible on a live dashboard.

| Page | Address | Who uses it |
|---|---|---|
| Keyboard | http://localhost:8000/ | End users: type and accept suggestions |
| Dashboard | http://localhost:8000/dashboard | Operators: monitor, run experiments, retrain |
| API docs | http://localhost:8000/docs | Developers: integrate via REST |

### J.2 Requirements

- Python 3.10 or newer (tested on 3.11).
- About 2 GB of free RAM; no GPU needed.
- A modern web browser.
- Roughly 3–6 minutes per training run on a 2-core CPU.

### J.3 Installation

```bash
git clone https://github.com/slowjerm1/Predictive-Keyboard-Model.git
cd Predictive-Keyboard-Model
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows, use .venv\Scripts\python instead of .venv/bin/python in every command.

### J.4 Prepare the data and train the models

The corpus is already in data/. Run the steps one by one (Figures I.1–I.4):

```bash
.venv/bin/python -m predictive_keyboard.cli prepare   # build the feature store
.venv/bin/python -m predictive_keyboard.cli train     # train and register v1 (active)
.venv/bin/python -m predictive_keyboard.cli retrain   # train a second model as the candidate
```

Or run everything, including the server, with one command: bash scripts/run_demo.sh

Optional: check the model in the terminal before serving (Figure I.5). Type a phrase, press Enter, and press Ctrl-D to quit.

```bash
.venv/bin/python -m predictive_keyboard.cli suggest
```

### J.5 Start the service

```bash
.venv/bin/python -m predictive_keyboard.cli serve
```

Wait for “Uvicorn running on http://0.0.0.0:8000” (Figure I.6), then open the pages in J.1. Stop the server with Ctrl-C.

### J.6 Using the keyboard

1. Open http://localhost:8000/. The box starts with an example phrase and three suggestions (Figure I.7).
2. Type a sentence. Suggestions update a quarter of a second after you stop typing.
3. Click a suggestion chip to insert the word (Figure I.8). The click is recorded as accepted feedback.
4. Read the badges under the chips: Model (which version answered), Arm (control or candidate), Latency, Cache (hit or miss) and Drift (OK or DRIFTED).
5. Repeat a phrase you typed before: Cache shows hit and latency drops to a few milliseconds (Figure I.9).

The model looks at the last three words only and knows Victorian English. Modern words such as “browser” are outside its vocabulary, so suggestions become generic (Figure I.18).

### J.7 Reading the dashboard

Open http://localhost:8000/dashboard (Figure I.11). It refreshes every two seconds.

| Panel | What it tells you | Figure |
|---|---|---|
| Summary cards | Requests, latency p50/p95, cache hit rate, drift, active model, experiment | I.12 |
| Requests / latency per minute | Load and responsiveness over time | I.13 |
| Drift chart | Jensen-Shannon score against the 0.35 threshold (red dashed line) | I.14, I.19 |
| A/B comparison | Requests and accepted suggestions per model version | I.14 |
| Validation loss | Training curve of every registered version | I.15 |
| Experiment control | Mode, traffic split, Apply, Trigger retrain, event log | I.15 |
| Model registry | Versions, roles, metrics, Activate / Make candidate | I.16 |
| Recent predictions | Live log of contexts, suggestions, arm, latency, cache | I.17 |

### J.8 Running an experiment: shadow, A/B, promote

1. Shadow test. In Experiment control, set Mode to Shadow and click Apply. Users still see only the active model; the candidate predicts silently on every request. Watch “top-1 agreement” on the Experiment card and the Shadow text in the keyboard's Arm badge (Figure I.10).
2. A/B test. Set Mode to A/B, move Candidate traffic (for example to 30%) and click Apply. That share of users is served by the candidate; a user always stays in the same group. Compare accepts against requests per version in the A/B chart (Figure I.14).
3. Promote. If the candidate performs at least as well, click Activate next to it in the Model registry (Figure I.16). It becomes the active model and the experiment returns to Off.
4. Roll back. Click Activate on the previous version at any time.

Make candidate in the registry marks a version as the candidate, but the running experiment keeps the candidate it already has. To point the experiment at a different version, send {"candidate_version": "v3"} to POST /api/experiment (see J.10).

### J.9 Monitoring drift and retraining

1. Watch the Drift card and chart. Below 0.35 the card is green; above it the card turns red and says “retraining recommended” (Figures I.19–I.20).
2. Click Trigger retrain. The status changes to “Retraining in progress…” and epochs appear in the event log (Figure I.21). The service keeps answering requests during training.
3. When the status shows “Last run: ok → vN”, the new version is in the registry as the candidate (Figures I.22–I.23).
4. Evaluate it with the steps in J.8 before activating it.

Retraining is limited to once every 300 seconds (PK_RETRAIN_COOLDOWN). Set PK_AUTO_RETRAIN=1 before starting the server to retrain automatically when drift exceeds the threshold.

### J.10 Using the REST API

Open http://localhost:8000/docs to try every endpoint in the browser (Figures I.26–I.27), or call it from any HTTP client (Figure I.25):

```bash
curl "http://localhost:8000/api/suggest?context=holmes%20looked%20at%20the"

curl -X POST http://localhost:8000/api/experiment \
     -H "Content-Type: application/json" \
     -d '{"mode": "ab", "candidate_traffic": 0.3}'
```

| Endpoint | Purpose |
|---|---|
| GET /api/suggest?context=…&top_k=3 | Next-word suggestions with version, arm, cache, latency |
| POST /api/feedback | Record an accepted suggestion (feeds CTR) |
| GET /api/metrics | Everything the dashboard shows, as JSON |
| GET /api/models | Registry listing with roles and metrics |
| POST /api/models/{v}/activate | Promote a version to active |
| POST /api/models/{v}/candidate | Set the candidate version |
| GET / POST /api/experiment | Read or change mode, traffic split, candidate |
| POST /api/retrain | Start a retrain (respects the cooldown) |
| GET /api/retrain/status | Retrain progress and history |
| GET /api/drift | Current drift score and threshold |
| GET /api/health | Liveness check and active model |

### J.11 Configuration

Settings are environment variables, set before running a command, for example PK_PORT=9000 .venv/bin/python -m predictive_keyboard.cli serve

| Variable | Default | Effect |
|---|---|---|
| PK_PORT / PK_HOST | 8000 / 0.0.0.0 | Server address |
| PK_EPOCHS / PK_BATCH_SIZE / PK_LR | 6 / 256 / 0.002 | Training settings |
| PK_CACHE_SIZE | 2048 | Number of cached contexts |
| PK_DRIFT_THRESHOLD / PK_DRIFT_WINDOW | 0.35 / 4000 | Drift alert level and window (tokens) |
| PK_RETRAIN_COOLDOWN | 300 | Minimum seconds between retrains |
| PK_AUTO_RETRAIN | 0 | 1 = retrain automatically on drift |

### J.12 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| “Model: error” on the keyboard, or HTTP 503 | No model is registered. Run cli train, then restart cli serve. |
| Address already in use | Port 8000 is taken. Stop the other process or set PK_PORT=9000. |
| Drift shows DRIFTED straight after start-up | The live window is still nearly empty, so the score is unreliable. It settles once a few hundred requests arrive. |
| Shadow mode shows no shadow output | No candidate is set for the experiment. Send {"candidate_version": "vN"} to POST /api/experiment. |
| Trigger retrain does nothing | The 300-second cooldown has not elapsed. Check GET /api/retrain/status. |
| Training is slow | Expected on CPU (3–6 minutes). Lower PK_EPOCHS for a quick demo. |

---

## Suggested in-text pointers for the report body

**§4.6 (API):** The prediction service exposes eleven REST endpoints, documented automatically by FastAPI's OpenAPI page at /docs. Figures I.25 to I.27 in Appendix I show a live call to /api/suggest from the terminal and from the interactive documentation, including the JSON returned to the client; Appendix J §J.10 lists every endpoint with an example.

**§4.7 (Dashboard):** Figures I.7 to I.24 in Appendix I show the keyboard and the live dashboard running against the trained models, with numbered callouts explaining each panel, and Appendix J is a step-by-step user guide covering installation, experiments, drift monitoring and retraining.
