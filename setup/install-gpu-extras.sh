#!/usr/bin/env bash
# GPU-box extras for phase 8, in their own environment (~/aidesk-gpu/venv) so AI Desk's own
# environment stays small: Unsloth (brings torch, transformers, peft, trl, bitsandbytes) for QLoRA,
# and diffusers for the SDXL worker. Model weights download on first use into ~/.cache/huggingface.
set -euo pipefail
VENV="$HOME/aidesk-gpu/venv"
mkdir -p "$HOME/aidesk-gpu"
# The GPU image is minimal. Triton (Unsloth's kernels) compiles small C launchers at run time against
# the Python headers, and OpenCV (pulled in by SDXL's invisible watermark) needs libGL and GLib.
if ! command -v gcc >/dev/null 2>&1 || [ ! -f /usr/include/python3.12/Python.h ] || ! ldconfig -p | grep -q libGL.so.1; then
  echo "== installing gcc, Python headers, libGL and GLib"
  sudo apt-get update -qq && sudo apt-get install -y -qq gcc libc6-dev python3.12-dev libgl1 libglib2.0-0 >/dev/null
fi
[ -x "$VENV/bin/python" ] || uv venv -q --python 3.12 "$VENV"
echo "== unsloth, torch and friends (a few minutes)"
uv pip install -q --python "$VENV/bin/python" unsloth
echo "== diffusers, invisible watermark and the worker's web server"
uv pip install -q --python "$VENV/bin/python" diffusers invisible-watermark fastapi uvicorn pydantic numpy httpx
"$VENV/bin/python" - <<'PY'
import diffusers, torch, transformers
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}), GPU: {gpu}")
print(f"diffusers {diffusers.__version__}, transformers {transformers.__version__}")
PY
