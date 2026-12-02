#!/usr/bin/env bash
# End-to-end demo: data -> train v1 -> train v2 (candidate) -> serve.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY=python3

if [ ! -f data/sherlock-holm.es_stories_plain-text_advs.txt ]; then
  echo "== downloading corpus"
  "$PY" scripts/download_data.py
fi

echo "== training initial model (v1)"
"$PY" -m predictive_keyboard.cli train

echo "== training candidate model (v2) for A/B + shadow demos"
"$PY" -m predictive_keyboard.cli retrain

echo "== serving on http://localhost:${PK_PORT:-8000}"
echo "   keyboard:  http://localhost:${PK_PORT:-8000}/"
echo "   dashboard: http://localhost:${PK_PORT:-8000}/dashboard"
exec "$PY" -m predictive_keyboard.cli serve
