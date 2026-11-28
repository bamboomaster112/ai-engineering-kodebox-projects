#!/usr/bin/env bash
# Install the local safety model, Qwen3Guard-Gen-0.6B (Qwen, Apache-2.0), and start its server.
#
#   ./setup/install-guard.sh            # install (once) and start on 127.0.0.1:8004 in tmux "aidesk-guard"
#
# CPU box: a small venv with CPU-only torch (~/aidesk-guard/venv). GPU box: reuses ~/aidesk-gpu/venv,
# which already has CUDA torch, transformers and FastAPI. The model revision is pinned in
# config/guard-models.json. Use it from AI Desk with:
#   AIDESK_MODEL_SAFETY=guard:Qwen/Qwen3Guard-Gen-0.6B
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
export PATH="$HOME/.local/bin:$PATH"
MODEL="${AIDESK_GUARD_MODEL:-Qwen/Qwen3Guard-Gen-0.6B}"

if command -v nvidia-smi >/dev/null 2>&1 && [ -x "$HOME/aidesk-gpu/venv/bin/python" ]; then
  PY="$HOME/aidesk-gpu/venv/bin/python"
else
  VENV="$HOME/aidesk-guard/venv"
  if [ ! -x "$VENV/bin/python" ]; then
    echo "== creating $VENV (CPU-only torch)"
    uv venv -q -p 3.12 "$VENV"
    VIRTUAL_ENV="$VENV" uv pip install -q --index-url https://download.pytorch.org/whl/cpu torch
    VIRTUAL_ENV="$VENV" uv pip install -q "transformers>=4.51" fastapi uvicorn pydantic huggingface_hub
  fi
  PY="$VENV/bin/python"
fi
"$PY" -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)"

echo "== downloading $MODEL (pinned revision from config/guard-models.json)"
HF_HUB_DISABLE_TELEMETRY=1 "$PY" - "$MODEL" <<'PYEOF'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download
model = sys.argv[1]
rev = json.loads(Path("config/guard-models.json").read_text()).get(model, "main")
path = snapshot_download(model, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "merges.txt"])  # nosec B615 - revision pinned in config/guard-models.json
print("cached at", path)
PYEOF

tmux kill-session -t =aidesk-guard 2>/dev/null || true
tmux new-session -d -s aidesk-guard "cd $REPO && env PYTHONPATH=$REPO/src HF_HUB_DISABLE_TELEMETRY=1 \
  AIDESK_GUARD_MODEL=$MODEL $PY -m aidesk.guardrails.guard_server --port 8004 2>&1 | tee -a $REPO/var/guard-server.log"
for _ in $(seq 1 120); do
  if curl -fsS http://127.0.0.1:8004/health 2>/dev/null | grep -q '"loaded":true'; then
    curl -fsS http://127.0.0.1:8004/health; echo; exit 0
  fi
  sleep 1
done
echo "the safety model did not come up; see var/guard-server.log"; exit 1
