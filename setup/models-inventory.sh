#!/usr/bin/env bash
# Print the Ollama models on this box as Markdown table rows for MODELS.md (digest, size, date).
set -euo pipefail
command -v ollama >/dev/null || { echo "ollama is not installed"; exit 1; }
BOX="$(hostname)"
curl -fsS http://127.0.0.1:11434/api/tags | python3 -c '
import json, sys
box = sys.argv[1]
for m in json.load(sys.stdin)["models"]:
    print(f"| {box} | {m[\"name\"]} | {m[\"digest\"][:12]} | {m[\"size\"] / 1e9:.2f} GB | {m[\"modified_at\"][:10]} |")
' "$BOX"
