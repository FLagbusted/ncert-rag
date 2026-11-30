#!/usr/bin/env bash
# One-time setup on Linux, macOS or a Jetson:  ./setup.sh [tenant] [--prepared]
# Installs the Python env, Ollama and the models, downloads the books and builds the index.
# Re-running is safe; finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")"
TENANT=${1:-school}
SETUP_MODE=${2:-}
if [ -n "$SETUP_MODE" ] && [ "$SETUP_MODE" != --prepared ]; then
  echo "Usage: ./setup.sh [tenant] [--prepared]" >&2
  exit 2
fi
MODEL=${MODEL:-gemma4:12b}

if [ -f /etc/nv_tegra_release ]; then
  echo "== Jetson detected"
  MODEL=$MODEL scripts/setup_jetson.sh
else
  echo "== Python env"
  python3 -m venv .venv
  .venv/bin/pip install -q -r requirements.txt

  echo "== Ollama"
  if ! command -v ollama >/dev/null; then
    if [ "$(uname)" = Darwin ]; then
      echo "Install Ollama from https://ollama.com/download/mac, open it once, then re-run ./setup.sh"
      exit 1
    fi
    curl -fsSL https://ollama.com/install.sh | sh
  fi
  curl -s -m 2 localhost:11434/api/version >/dev/null || { (nohup ollama serve >/dev/null 2>&1 &); sleep 3; }
  ollama show "$MODEL" >/dev/null 2>&1 || ollama pull "$MODEL"

  echo "== Embedding model"
  .venv/bin/python -c "import os; os.environ['DISABLE_SAFETENSORS_CONVERSION'] = '1'; from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', model_kwargs={'use_safetensors': False})"
fi

if [ "$SETUP_MODE" = --prepared ]; then
  echo "== Prepared textbooks and index"
  ./rag setup-ready --tenant "$TENANT"
else
  echo "== Books"
  ./rag setup-books --tenant "$TENANT"

  echo "== Index (slow on CPU: allow an hour or more)"
  ./rag check --tenant "$TENANT"
  ./rag ingest --tenant "$TENANT"
fi

echo "Done. Start the teacher page: ./rag serve --tenant $TENANT"
