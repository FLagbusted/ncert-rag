#!/usr/bin/env bash
# One-time setup on a Jetson (JetPack 6, e.g. AGX Orin) without sudo.
# Installs: .venv (keeps the system CUDA torch), Ollama in ~/.local/ollama as a user
# service, the gemma4:12b LLM and the bge-m3 embedding model. Re-running is safe.
set -euo pipefail
cd "$(dirname "$0")/.."
OLLAMA_VERSION=${OLLAMA_VERSION:-v0.40.11}
MODEL=${MODEL:-gemma4:12b}

echo "== Python env"
python3 -c "import torch; assert torch.cuda.is_available(), 'need JetPack CUDA torch'"
TORCH=$(python3 -c "import torch; print(torch.__version__)")
python3 -m venv --system-site-packages .venv
echo "torch==$TORCH" > .venv/constraints.txt
.venv/bin/pip install -q -c .venv/constraints.txt -r requirements.txt "pillow>=10" "scipy>=1.11"

echo "== Ollama $OLLAMA_VERSION"
if [ ! -x ~/.local/ollama/bin/ollama ]; then
  mkdir -p ~/.local/ollama
  for t in ollama-linux-arm64 ollama-linux-arm64-jetpack6; do
    curl -fsSL "https://github.com/ollama/ollama/releases/download/$OLLAMA_VERSION/$t.tar.zst" \
      | tar --zstd -x -C ~/.local/ollama
  done
  rm -rf ~/.local/ollama/lib/ollama/cuda_v12 ~/.local/ollama/lib/ollama/cuda_v13  # desktop GPUs
fi
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/ollama.service <<UNIT
[Unit]
Description=Ollama (user-space, JetPack 6 CUDA) for ncert-rag
[Service]
ExecStart=%h/.local/ollama/bin/ollama serve
Environment=OLLAMA_HOST=127.0.0.1:11434
Environment=OLLAMA_KEEP_ALIVE=30m
Restart=on-failure
[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now ollama
sleep 3

echo "== Models"
if ! ~/.local/ollama/bin/ollama show "$MODEL" >/dev/null 2>&1; then
  ~/.local/ollama/bin/ollama pull "$MODEL"
fi
.venv/bin/python -c "import os; os.environ['DISABLE_SAFETENSORS_CONVERSION'] = '1'; from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-m3', model_kwargs={'use_safetensors': False})"

echo "== Tests"
PYTHONPATH=src PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -q
echo "Done. Start Ollama at boot (needs admin once): sudo loginctl enable-linger $USER"
