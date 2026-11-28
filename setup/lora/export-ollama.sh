#!/usr/bin/env bash
# Serve the fine-tuned model through Ollama: merge the adapter, convert to GGUF, create an Ollama model.
#
#   ./setup/lora/export-ollama.sh var/lora/qwen3-1.7b-support-v2 aidesk-support:1.7b
#
# Conversion uses llama.cpp's own Python converter (no compiling) in a separate small venv, so the GPU
# venv's torch is never touched. q8_0 keeps the quality of the fp16 merge at half the size. The chat
# template and stop settings are copied from the Ollama library's Qwen3, so the model behaves like the
# other Qwen3 models in AI Desk (thinking switch included). Everything stays on 127.0.0.1.
set -euo pipefail
RUN_DIR="${1:?usage: $0 <run dir with adapter/> <ollama model name>}"
NAME="${2:?usage: $0 <run dir> <ollama model name>}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
GPU_PY="$HOME/aidesk-gpu/venv/bin/python"
LLAMA_DIR="$HOME/llama.cpp"
GGUF_VENV="$HOME/aidesk-gguf/venv"
export PATH="$HOME/.local/bin:$PATH"
cd "$REPO"

echo "== 1/4 merge the adapter into fp16 Qwen3-1.7B"
[ -f "$RUN_DIR/merged/config.json" ] || "$GPU_PY" setup/lora/merge.py --adapter "$RUN_DIR/adapter"

echo "== 2/4 llama.cpp converter (Python only)"
if [ ! -d "$LLAMA_DIR" ]; then
  git clone -q --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi
echo "llama.cpp commit $(git -C "$LLAMA_DIR" rev-parse --short HEAD)"
if [ ! -x "$GGUF_VENV/bin/python" ]; then
  uv venv -q "$GGUF_VENV"
  VIRTUAL_ENV="$GGUF_VENV" uv pip install -q -r "$LLAMA_DIR/requirements/requirements-convert_hf_to_gguf.txt"
fi

# The merged model's tokenizer files were written by transformers 5, whose tokenizer_config.json the
# converter's transformers 4 cannot read. The adapter never changes the tokenizer, so use Qwen's originals.
"$GPU_PY" - "$RUN_DIR/merged" <<'PY'
import shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download
src = Path(snapshot_download("Qwen/Qwen3-1.7B", allow_patterns=["tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"]))  # nosec B615 - files already in the cache from the training run
for f in src.iterdir():
    shutil.copy(f, Path(sys.argv[1]) / f.name)
print("tokenizer files from Qwen/Qwen3-1.7B:", sorted(p.name for p in src.iterdir()))
PY

echo "== 3/4 convert to GGUF (q8_0)"
GGUF="$RUN_DIR/$(echo "$NAME" | tr ':/' '--')-q8_0.gguf"
[ -f "$GGUF" ] || "$GGUF_VENV/bin/python" "$LLAMA_DIR/convert_hf_to_gguf.py" "$RUN_DIR/merged" \
  --outtype q8_0 --outfile "$GGUF"
ls -la "$GGUF"

echo "== 4/4 ollama create $NAME"
ollama list | grep -q '^qwen3:4b' || ollama pull qwen3:4b
{
  echo "FROM $(realpath "$GGUF")"
  echo 'TEMPLATE """'"$(ollama show qwen3:4b --template)"'"""'
  ollama show qwen3:4b --parameters | awk 'NF>=2 {k=$1; $1=""; sub(/^ /,""); print "PARAMETER", k, $0}'
  echo 'LICENSE """Apache-2.0 (Qwen3-1.7B by Qwen; LoRA adapter trained for AI Desk on data written by local Qwen3)"""'
} > "$RUN_DIR/Modelfile"
ollama create "$NAME" -f "$RUN_DIR/Modelfile"
ollama list | grep "^${NAME%%:*}"
