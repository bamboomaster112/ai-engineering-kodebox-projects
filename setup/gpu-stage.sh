#!/usr/bin/env bash
# One GPU workload at a time on the 16 GB T4. Moves the GPU between stages:
#   ./setup/gpu-stage.sh chat     unload the image model; Ollama loads Qwen3 on demand
#   ./setup/gpu-stage.sh images   unload Ollama's models, start the SDXL worker on 127.0.0.1:8003
#   ./setup/gpu-stage.sh train    unload both, for QLoRA training
#   ./setup/gpu-stage.sh k8s      unload everything else; vLLM pods on k3s take the GPU (phase 9)
#   ./setup/gpu-stage.sh status   what is using the GPU now
# Every stage except k8s also scales the k3s model servers to zero, if they exist.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
WORKER="http://127.0.0.1:8003"
GPU_PY="$HOME/aidesk-gpu/venv/bin/python"

unload_ollama() {
  for m in $(ollama ps 2>/dev/null | awk 'NR>1 {print $1}'); do ollama stop "$m" && echo "unloaded $m"; done
}
unload_images() {
  curl -fsS -X POST "$WORKER/unload" >/dev/null 2>&1 && echo "unloaded the SDXL model" || true
}
unload_k8s() {
  if command -v kubectl >/dev/null 2>&1 && [ -r /etc/rancher/k3s/k3s.yaml ]; then
    KUBECONFIG=/etc/rancher/k3s/k3s.yaml kubectl scale deploy/aidesk-decode -n aidesk-llmd --replicas=0 \
      >/dev/null 2>&1 && echo "scaled the vLLM pods to zero" || true
  fi
}
stop_guard() {
  tmux kill-session -t =aidesk-guard 2>/dev/null && echo "stopped the safety model server" || true
}
status() {
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
  ollama ps 2>/dev/null | awk 'NR>1 {print "ollama:", $1, $3, $4}'
  if [ -r /etc/rancher/k3s/k3s.yaml ]; then
    KUBECONFIG=/etc/rancher/k3s/k3s.yaml kubectl get pods -n aidesk-llmd --no-headers 2>/dev/null \
      | awk '{print "k8s:", $1, $3}' || true
  fi
  local health
  if health="$(curl -fsS "$WORKER/health" 2>/dev/null)"; then
    printf '%s' "$health" | python3 -c 'import json,sys; h=json.load(sys.stdin); print("images:", "loaded" if h["loaded"] else "idle", h.get("vram_used_gb", ""))'
  else
    echo "images: worker not running"
  fi
}

case "${1:-status}" in
  chat) unload_images; unload_k8s ;;
  images)
    unload_ollama; unload_k8s
    if ! curl -fsS "$WORKER/health" >/dev/null 2>&1; then
      [ -x "$GPU_PY" ] || { echo "Run ./setup/install-gpu-extras.sh first"; exit 1; }
      tmux kill-session -t =aidesk-gpu 2>/dev/null || true
      tmux new-session -d -s aidesk-gpu -n images "cd $REPO && env PYTHONPATH=$REPO/src HF_HUB_DISABLE_TELEMETRY=1 \
        $GPU_PY -m aidesk.images.worker --port 8003 2>&1 | tee -a $REPO/var/image-worker.log"
      for _ in $(seq 60); do curl -fsS "$WORKER/health" >/dev/null 2>&1 && break; sleep 1; done
    fi
    echo "loading SDXL (the first time downloads about 7 GB)"
    curl -fsS -X POST "$WORKER/load" --max-time 1800 | python3 -c 'import json,sys; print(json.load(sys.stdin))'
    ;;
  train) unload_images; unload_ollama; unload_k8s ;;
  k8s) unload_images; unload_ollama; stop_guard ;;
  status) ;;
  *) echo "usage: $0 chat|images|train|k8s|status"; exit 2 ;;
esac
status
