#!/usr/bin/env bash
# Install Ollama as a systemd service that listens on 127.0.0.1 only, then pull models.
#   ./setup/install-ollama.sh                  the embedding model only (AI Engineering box)
#   ./setup/install-ollama.sh qwen3:0.6b       also pull extra models
# Settings (environment): OLLAMA_CONTEXT_LENGTH (default 8192), OLLAMA_KEEP_ALIVE (default 30m),
# OLLAMA_MAX_LOADED_MODELS (default 2). On the GPU box: 16384, 30m and 3 (Qwen3 4B + 8B + the embedder
# fit in the T4's 15 GB, so calls do not swap models in and out).
# Only pull official, licensed models: see MODELS.md.
set -euo pipefail

CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-8192}"
KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-30m}"
MAX_LOADED="${OLLAMA_MAX_LOADED_MODELS:-2}"
EMBED_MODEL="${AIDESK_EMBED_MODEL:-qwen3-embedding:0.6b}"

# Install when the binary or the service is missing (an interrupted download can leave a partial
# binary without the service). The download is large, so retry if the connection drops.
if ! command -v ollama >/dev/null 2>&1 || ! systemctl cat ollama.service >/dev/null 2>&1; then
  echo "== installing Ollama with the official install script"
  curl -fsSL https://ollama.com/install.sh -o /tmp/ollama-install.sh
  for attempt in 1 2 3; do
    sh /tmp/ollama-install.sh && break
    [ "$attempt" = 3 ] && { echo "Ollama install failed three times"; exit 1; }
    echo "== download interrupted; retrying ($attempt of 3)"; sleep 5
  done
fi

# Ollama picks a 4k context below 24 GiB of VRAM (and on CPU-only boxes) and silently cuts longer
# prompts, so set it explicitly. Bind to localhost: the model server is never published.
# systemd applies drop-ins in name order and the last one wins. Some images ship their own drop-in
# (the GPU image sets OLLAMA_MAX_LOADED_MODELS=1), so ours is named to sort last.
echo "== configuring the service (127.0.0.1:11434, context ${CONTEXT_LENGTH}, keep loaded ${KEEP_ALIVE}, ${MAX_LOADED} models)"
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo rm -f /etc/systemd/system/ollama.service.d/aidesk.conf
sudo tee /etc/systemd/system/ollama.service.d/zz-aidesk.conf >/dev/null <<EOF
[Service]
Environment="OLLAMA_HOST=127.0.0.1:11434"
Environment="OLLAMA_CONTEXT_LENGTH=${CONTEXT_LENGTH}"
Environment="OLLAMA_KEEP_ALIVE=${KEEP_ALIVE}"
Environment="OLLAMA_MAX_LOADED_MODELS=${MAX_LOADED}"
EOF
sudo systemctl daemon-reload
sudo systemctl enable ollama >/dev/null 2>&1 || true
sudo systemctl restart ollama

for _ in $(seq 60); do
  curl -fsS http://127.0.0.1:11434/api/version >/dev/null 2>&1 && break
  sleep 1
done
echo "== ollama $(curl -fsS http://127.0.0.1:11434/api/version)"
echo "== effective settings: $(systemctl show ollama -p Environment | tr ' ' '\n' | grep -E 'OLLAMA_(HOST|CONTEXT|KEEP|MAX_LOADED)' | tr '\n' ' ')"

for model in "$EMBED_MODEL" "$@"; do
  echo "== pulling ${model}"
  ollama pull "$model"
done

echo "== listening sockets (expect 127.0.0.1:11434 only)"
ss -ltn | awk 'NR==1 || /:11434/'
ollama list
