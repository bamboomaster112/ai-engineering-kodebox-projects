#!/usr/bin/env bash
# Deploy AI Desk's inference pool on k3s: two model-server replicas behind llm-d's router.
#
#   ./setup/k8s/deploy-llmd.sh gpu      # vLLM v0.26.0 serving Qwen/Qwen3-1.7B (+ the AI Desk LoRA adapter)
#   ./setup/k8s/deploy-llmd.sh sim      # llm-d's GPU-free vLLM simulator (dry run on any box)
#   ./setup/k8s/deploy-llmd.sh down     # remove it all (namespace and router)
#   LORA=0 ./setup/k8s/deploy-llmd.sh gpu   # without the LoRA adapter
#
# Afterwards, on this box only:
#   http://127.0.0.1:8200/v1   the llm-d router (Envoy + Endpoint Picker): prefix- and load-aware routing
#   http://127.0.0.1:8201/v1   one replica directly, for comparison
# Both are kubectl port-forwards bound to 127.0.0.1, kept alive in tmux session "aidesk-k8s".
set -euo pipefail
MODE="${1:?usage: $0 gpu|sim|down}"
NS=aidesk-llmd
ROUTER_CHART=oci://ghcr.io/llm-d/charts/llm-d-router-standalone
ROUTER_VERSION=v0.10.0              # llm-d v0.9.0
VLLM_IMAGE=docker.io/vllm/vllm-openai:v0.26.0
SIM_IMAGE=ghcr.io/llm-d/llm-d-inference-sim:v0.10.2
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml

if [ "$MODE" = "down" ]; then
  tmux kill-session -t =aidesk-k8s 2>/dev/null || true
  helm uninstall aidesk -n "$NS" 2>/dev/null || true
  kubectl delete namespace "$NS" --ignore-not-found --wait=true
  exit 0
fi

kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f - >/dev/null

echo "== llm-d router $ROUTER_VERSION (standalone: Envoy sidecar + Endpoint Picker)"
helm upgrade --install aidesk "$ROUTER_CHART" --version "$ROUTER_VERSION" -n "$NS" \
  -f "$REPO/k8s/llmd/router.values.yaml" --wait --timeout 10m

ADAPTER_DIR="$REPO/var/lora/served"
render() {  # render() <replicas>: fill in k8s/llmd/modelserver.yaml.tmpl for this mode
  LORA="${LORA:-1}" MODE="$MODE" REPLICAS="$1" HOME_DIR="$HOME" ADAPTER_DIR="$ADAPTER_DIR" VLLM_IMAGE="$VLLM_IMAGE" \
  SIM_IMAGE="$SIM_IMAGE" python3 - "$REPO/k8s/llmd/modelserver.yaml.tmpl" <<'PY'
import json, os, sys
from pathlib import Path
from string import Template
mode, home, adapters = os.environ["MODE"], os.environ["HOME_DIR"], os.environ["ADAPTER_DIR"]
lora = os.environ.get("LORA", "1") == "1" and (Path(adapters) / "aidesk-support" / "adapter_config.json").is_file()
if mode == "gpu":
    args = ["Qwen/Qwen3-1.7B", "--served-model-name", "qwen3-1.7b", "--dtype", "half",
            "--max-model-len", "8192", "--gpu-memory-utilization", "0.40", "--max-num-seqs", "32",
            "--enable-prefix-caching", "--disable-access-log-for-endpoints=/health,/metrics,/v1/models"]
    if lora:
        args += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", "aidesk-support=/adapters/aidesk-support"]
    v = dict(IMAGE=os.environ["VLLM_IMAGE"], COMMAND='command: ["vllm", "serve"]', RUNTIME_CLASS="runtimeClassName: nvidia",
             ENV=[{"name": "HF_HUB_OFFLINE", "value": "1"}, {"name": "HF_HUB_CACHE", "value": "/hf/hub"},
                  {"name": "USER", "value": "llm-d"}],
             RESOURCES={"requests": {"nvidia.com/gpu": 1, "cpu": "1", "memory": "3Gi"},
                        "limits": {"nvidia.com/gpu": 1, "memory": "7Gi"}},
             MOUNTS=[{"name": "hf", "mountPath": "/hf", "readOnly": True}, {"name": "shm", "mountPath": "/dev/shm"},
                     {"name": "adapters", "mountPath": "/adapters", "readOnly": True}],
             VOLUMES=[{"name": "hf", "hostPath": {"path": f"{home}/.cache/huggingface", "type": "Directory"}},
                      {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "1Gi"}},
                      {"name": "adapters", "hostPath": {"path": adapters, "type": "DirectoryOrCreate"}}])
else:
    args = ["--model", "qwen3-1.7b", "--port", "8000", "--time-to-first-token", "120ms",
            "--inter-token-latency", "12ms", "--max-num-seqs", "8",
            "--lora-modules", json.dumps({"name": "aidesk-support", "path": "/adapters", "base_model_name": "qwen3-1.7b"})]
    v = dict(IMAGE=os.environ["SIM_IMAGE"], COMMAND="", RUNTIME_CLASS="", ENV=[],
             RESOURCES={"requests": {"cpu": "100m", "memory": "64Mi"}, "limits": {"memory": "256Mi"}},
             MOUNTS=[], VOLUMES=[])
v.update(MODE=mode, REPLICAS=os.environ["REPLICAS"], ARGS=args)
print(Template(Path(sys.argv[1]).read_text()).substitute(
    {k: (json.dumps(x) if isinstance(x, (list, dict)) else x) for k, x in v.items()}))
print(f"# lora adapter: {'yes' if lora and mode == 'gpu' else 'no'}", file=sys.stderr)
PY
}

echo "== model servers ($MODE): first replica, then the second (vLLM measures free GPU memory at start)"
render 1 | kubectl apply -n "$NS" -f -
kubectl rollout status -n "$NS" deploy/aidesk-decode --timeout=20m
render 2 | kubectl apply -n "$NS" -f -
kubectl rollout status -n "$NS" deploy/aidesk-decode --timeout=20m
kubectl get pods -n "$NS" -o wide

echo "== port-forwards on 127.0.0.1 (tmux aidesk-k8s)"
tmux kill-session -t =aidesk-k8s 2>/dev/null || true
tmux new-session -d -s aidesk-k8s -n router \
  "while true; do kubectl port-forward -n $NS --address 127.0.0.1 svc/aidesk-epp 8200:80; sleep 2; done"
POD=$(kubectl get pods -n "$NS" -l llm-d.ai/role=decode -o jsonpath='{.items[0].metadata.name}')
tmux new-window -t =aidesk-k8s: -n direct \
  "while true; do kubectl port-forward -n $NS --address 127.0.0.1 pod/$POD 8201:8000; sleep 2; done"
for _ in $(seq 1 30); do curl -fsS http://127.0.0.1:8200/v1/models >/dev/null 2>&1 && break; sleep 2; done
echo "router models: $(curl -fsS http://127.0.0.1:8200/v1/models | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"]])')"
curl -fsS http://127.0.0.1:8200/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-1.7b","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":30}' \
  | python3 -c 'import json,sys; r=json.load(sys.stdin); print("router reply:", r["choices"][0]["message"]["content"][:120])'
