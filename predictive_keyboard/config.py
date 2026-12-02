"""Central configuration. Every knob can be overridden via environment variables."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = Path(os.environ.get("PK_DATA_PATH", ROOT / "data" / "sherlock-holm.es_stories_plain-text_advs.txt"))

ARTIFACTS_DIR = Path(os.environ.get("PK_ARTIFACTS_DIR", ROOT / "artifacts"))
FEATURE_STORE_DIR = ARTIFACTS_DIR / "feature_store"
REGISTRY_DIR = ARTIFACTS_DIR / "registry"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
EXPERIMENT_PATH = ARTIFACTS_DIR / "experiment.json"
LOG_DIR = ARTIFACTS_DIR / "logs"

# ---------------------------------------------------------------- dataset
SEQUENCE_LENGTH = 4            # 3 context words + 1 target (as in the tutorial)
CONTEXT_LENGTH = SEQUENCE_LENGTH - 1
VAL_FRACTION = float(os.environ.get("PK_VAL_FRACTION", 0.05))

# ---------------------------------------------------------------- model
EMBED_DIM = int(os.environ.get("PK_EMBED_DIM", 64))
HIDDEN_DIM = int(os.environ.get("PK_HIDDEN_DIM", 128))

# ---------------------------------------------------------------- training
EPOCHS = int(os.environ.get("PK_EPOCHS", 6))
BATCH_SIZE = int(os.environ.get("PK_BATCH_SIZE", 256))
LEARNING_RATE = float(os.environ.get("PK_LR", 2e-3))
GRAD_CLIP = 1.0
SEED = 42

# ---------------------------------------------------------------- serving
HOST = os.environ.get("PK_HOST", "0.0.0.0")
PORT = int(os.environ.get("PK_PORT", 8000))
TOP_K = 3
CACHE_SIZE = int(os.environ.get("PK_CACHE_SIZE", 2048))
BATCH_WINDOW_MS = int(os.environ.get("PK_BATCH_WINDOW_MS", 20))
MAX_BATCH_SIZE = int(os.environ.get("PK_MAX_BATCH", 64))

# ---------------------------------------------------------------- monitoring
DRIFT_THRESHOLD = float(os.environ.get("PK_DRIFT_THRESHOLD", 0.35))
DRIFT_WINDOW = int(os.environ.get("PK_DRIFT_WINDOW", 4000))
RETRAIN_CHECK_SECONDS = int(os.environ.get("PK_RETRAIN_CHECK", 30))
RETRAIN_COOLDOWN_SECONDS = int(os.environ.get("PK_RETRAIN_COOLDOWN", 300))
AUTO_RETRAIN = os.environ.get("PK_AUTO_RETRAIN", "0") == "1"
