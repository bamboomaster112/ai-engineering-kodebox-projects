#!/usr/bin/env bash
# The phase 8 follow-ups and phase 9, as one unattended GPU session (docs/labs/09-serving-at-scale.md).
#
#   ./setup/gpu-session-09.sh            # every step, in order
#   ./setup/gpu-session-09.sh k8s bench  # chosen steps only
#
# Steps: prep mixed lora export bench-ollama guard4b k8s llmd-gate pack down
# Each step logs to ~/session09/<step>.log and adds one line to ~/session09/summary.jsonl; a failed step
# is recorded and the session moves on. The GPU has one job at a time (setup/gpu-stage.sh).
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
export PATH="$HOME/.local/bin:$PATH"
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml
export AIDESK_DAILY_TOKEN_CAP=900000           # KodeKey still meters the judge and, in two profiles, the guard
OUT="$HOME/session09"
GPU_PY="$HOME/aidesk-gpu/venv/bin/python"
mkdir -p "$OUT"
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(prep mixed lora export bench-ollama guard4b k8s llmd-gate pack down)

note() { printf '%s\n' "$1" >> "$OUT/summary.jsonl"; echo "$1"; }
summary_of() {  # summary_of <eval report>: the gate's headline numbers as one JSON line
  python3 - "$1" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["summary"]
keys = ("profile", "retrieval_hit_rate", "fact_rate", "cited_expected_doc_rate", "faithfulness", "relevancy",
        "abstention_rate", "guardrails_ok", "tokens_per_answer_mean", "model_seconds_p50", "model_seconds_p95")
print(json.dumps({k: r.get(k) for k in keys} | {"by_kind": {k: v for k, v in r.get("by_kind", {}).items()
                                                            if k in ("multi", "followup", "no_answer")}}))
PY
}

step_prep() {
  git pull -q && uv sync -q && ./setup/install-gpu-extras.sh >/dev/null
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
  echo "unsloth repos in the HF cache: $(ls ~/.cache/huggingface/hub | grep -ci unsloth)"
  ls ~/.cache/huggingface/hub | grep -i unsloth || true
}
step_mixed() {
  ./setup/gpu-stage.sh chat
  AIDESK_PROFILE=gpu-mixed uv run pytest -m live tests/evals/test_evals.py -q
  local rc=$?
  summary_of reports/live/support-evals-gpu-mixed.json
  return $rc
}
step_lora() {
  ./setup/gpu-stage.sh chat
  AIDESK_PROFILE=gpu-local uv run python setup/lora/make_dataset.py --out var/lora/dataset-v2.jsonl || return 1
  ./setup/gpu-stage.sh train
  "$GPU_PY" setup/lora/train.py --data var/lora/dataset-v2.jsonl --out var/lora/qwen3-1.7b-support-v2 || return 1
  "$GPU_PY" setup/lora/evaluate.py --data var/lora/dataset-v2.jsonl \
    --adapter var/lora/qwen3-1.7b-support-v2/adapter --out reports/live/lora-eval-v2.json || return 1
  grep -o '"base_model_name_or_path": "[^"]*"' var/lora/qwen3-1.7b-support-v2/adapter/adapter_config.json
  mkdir -p var/lora/served && rm -rf var/lora/served/aidesk-support \
    && cp -r var/lora/qwen3-1.7b-support-v2/adapter var/lora/served/aidesk-support
}
step_export() {
  ./setup/lora/export-ollama.sh var/lora/qwen3-1.7b-support-v2 aidesk-support:1.7b || return 1
  ollama pull qwen3:1.7b >/dev/null && ./setup/gpu-stage.sh chat
  uv run python setup/lora/evaluate_ollama.py --data var/lora/dataset-v2.jsonl \
    --model aidesk-support:1.7b --model qwen3:1.7b
}
step_bench-ollama() {
  ./setup/gpu-stage.sh chat
  uv run python setup/k8s/bench.py --label ollama --concurrency 1 8 16 \
    --target ollama-qwen3-1.7b-q4=http://127.0.0.1:11434/v1@qwen3:1.7b
}
step_guard4b() {
  ./setup/gpu-stage.sh train   # nothing else on the GPU
  AIDESK_GUARD_MODEL=Qwen/Qwen3Guard-Gen-4B ./setup/install-guard.sh || return 1
  AIDESK_PROFILE=kodekey AIDESK_MODEL_SAFETY=guard:Qwen/Qwen3Guard-Gen-4B \
    uv run python setup/guard_compare.py --safety-only --label safety-only-qwen3guard-4b
  local rc=$?
  tmux kill-session -t =aidesk-guard 2>/dev/null
  return $rc
}
step_k8s() {
  ./setup/gpu-stage.sh k8s
  ./setup/k8s/install-k3s.sh || return 1
  ./setup/k8s/deploy-llmd.sh gpu || return 1
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  uv run python setup/k8s/bench.py --label k8s --concurrency 1 8 16 \
    --target llmd-router=http://127.0.0.1:8200/v1@qwen3-1.7b \
    --target one-replica=http://127.0.0.1:8201/v1@qwen3-1.7b \
    --target llmd-router-lora=http://127.0.0.1:8200/v1@aidesk-support
}
step_llmd-gate() {
  AIDESK_PROFILE=k8s-llmd uv run pytest -m live tests/evals/test_evals.py -q
  local rc=$?
  summary_of reports/live/support-evals-k8s-llmd.json
  return $rc
}
step_pack() {  # every report from phases 8 and 9, trimmed, for the AI box (setup/pack_reports.py)
  python3 setup/pack_reports.py pack $(ls reports/live/support-evals-gpu-*.json reports/live/support-evals-k8s-llmd.json \
    reports/live/lora-*.json reports/live/bench-*.json reports/live/guard-compare-*.json reports/live/image-*.json \
    2>/dev/null) > "$OUT/pack.txt"
  head -n 1 "$OUT/pack.txt"; wc -l < "$OUT/pack.txt"
}
step_down() {
  ./setup/k8s/deploy-llmd.sh down
  sudo systemctl disable --now k3s 2>/dev/null && echo "k3s stopped and disabled at boot (start: sudo systemctl start k3s)"
  ./setup/gpu-stage.sh status
}

K8S_FAILED=0
for s in "${STEPS[@]}"; do
  if [ "$s" = "llmd-gate" ] && [ "$K8S_FAILED" = 1 ]; then
    note "{\"step\": \"$s\", \"skipped\": \"k8s failed\"}"; continue
  fi
  started=$(date +%s)
  echo "=== $s ($(date -u +%H:%M:%S) UTC)"
  "step_$s" > "$OUT/$s.log" 2>&1
  rc=$?
  tail -n 3 "$OUT/$s.log"
  [ "$s" = "k8s" ] && [ $rc -ne 0 ] && K8S_FAILED=1
  note "{\"step\": \"$s\", \"exit\": $rc, \"seconds\": $(( $(date +%s) - started ))}"
done
echo "SESSION09_DONE"
