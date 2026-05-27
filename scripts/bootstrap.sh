#!/usr/bin/env bash
# Bootstrap a fresh clone of LungAI: install deps, generate synthetic data,
# train a quick model, then start the dev server.
#
# Usage:  ./scripts/bootstrap.sh
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -d ".venv" ]; then
  echo "→ Creating Python venv at .venv"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "→ Installing backend dependencies"
pip install --upgrade pip
pip install -r backend/requirements.txt

if [ ! -f data/checkpoints/best.pt ]; then
  echo "→ No checkpoint found. Running quick training on synthetic data..."
  (cd backend && PYTHONPATH=. python -m app.ml.training.train --config ../configs/train.yaml --quick --device cpu)
fi

echo "→ Starting backend on :8000"
echo "   (Use a second terminal: cd frontend && npm install && npm run dev)"
(cd backend && PYTHONPATH=. uvicorn app.main:app --reload --port 8000)
