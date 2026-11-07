#!/usr/bin/env bash
# One-time setup on Linux, macOS or a Jetson:  ./setup.sh [tenant]
# Installs the Python env, Ollama and the models, downloads the books and builds the index.
# Re-running is safe; finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")"
TENANT=${1:-school}
DATASET_REPO=${DATASET_REPO:-IWontHug/ncert-textbooks}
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
  ollama pull "$MODEL"

  echo "== Embedding model"
  .venv/bin/python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', model_kwargs={'use_safetensors': False})"
fi

echo "== Books"
if ! find Dataset -name '*.pdf' -print -quit 2>/dev/null | grep -q .; then
  .venv/bin/hf download "$DATASET_REPO" --repo-type dataset --local-dir Dataset \
    || echo "HF download failed (private repo? run: .venv/bin/hf auth login). Using ncert.nic.in"
fi
# fills in every book the HF copy lacks; skips books already present
.venv/bin/python scripts/fetch_ncert.py Dataset || echo "Some books failed to download; re-run setup later"

echo "== Index (slow on CPU: allow an hour or more)"
./rag init --tenant "$TENANT"
./rag import-ncert --tenant "$TENANT" Dataset

# The one step a script must not take for a school. NCERT material may only be indexed
# once the school declares the basis on which it holds it, so the template is put in
# place and setup stops here rather than running an hour of work that indexes nothing.
BASIS="data/tenants/$TENANT/sources/ncert/LICENCE_BASIS.yaml"
if [ ! -f "$BASIS" ]; then
  mkdir -p "$(dirname "$BASIS")"
  cp config/LICENCE_BASIS.example.yaml "$BASIS"
  cat <<MSG

== One step left, and only the school can take it
The books are in place, but nothing is indexed yet: a school has to declare the basis
on which it holds this material. A copy of the template is now at

  $BASIS

Open it, set `basis` (school_own_copy or written_permission), `declared_by` and `date`,
then run ./setup.sh $TENANT again. It carries on from here.
MSG
  exit 1
fi

./rag check  --tenant "$TENANT"
./rag ingest --tenant "$TENANT"
echo "Done. Try: ./rag ask --tenant $TENANT --class 10 --subject science \"What is the function of the stomata?\""
