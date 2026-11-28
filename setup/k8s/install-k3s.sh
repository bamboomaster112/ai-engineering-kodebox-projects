#!/usr/bin/env bash
# Single-node k3s for phase 9: llm-d and vLLM on Kubernetes, on the box you already have.
#
#   ./setup/k8s/install-k3s.sh          # GPU box: k3s + NVIDIA runtime + device plugin (T4 time-sliced x2)
#   ./setup/k8s/install-k3s.sh --cpu    # any box: k3s only, for a dry run with llm-d's vLLM simulator
#
# Choices, and why:
#   - Traefik and ServiceLB are off: nothing in the cluster opens a port on the host. Clients reach the
#     router through `kubectl port-forward --address 127.0.0.1` (setup/k8s/deploy-llmd.sh).
#   - The API server keeps k3s's defaults (TLS, client certificates, no anonymous access); pods need it
#     on the node address, so it is not moved to 127.0.0.1.
#   - GPU: k3s picks up the NVIDIA container runtime when nvidia-container-toolkit is installed; the
#     device plugin (chart 0.19.2) advertises the T4 as two time-sliced nvidia.com/gpu, so two vLLM
#     pods can share it (each is given its own slice of memory).
# Undo everything with /usr/local/bin/k3s-uninstall.sh.
set -euo pipefail
MODE="${1:-gpu}"
DEVICE_PLUGIN_VERSION="0.19.2"
GAIE_VERSION="v1.5.0"   # Gateway API Inference Extension CRDs, as pinned by llm-d v0.9.0
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml

if [ "$MODE" != "--cpu" ]; then
  # The vLLM image is 8.9 GB compressed and about 20 GB unpacked; containerd holds both during the pull.
  free_gb=$(df -BG --output=avail / | tail -1 | tr -dc '0-9')
  if [ "$free_gb" -lt 35 ]; then
    echo "WARNING: ${free_gb} GB free on /; pulling vLLM needs about 35 GB. Free space first (for example"
    echo "         unused Hugging Face models: huggingface_hub.scan_cache_dir().delete_revisions(...))."
  fi
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  if ! command -v nvidia-ctk >/dev/null 2>&1; then
    echo "== installing nvidia-container-toolkit (NVIDIA's apt repository)"
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
    sudo apt-get update -qq && sudo apt-get install -y -qq nvidia-container-toolkit >/dev/null
  fi
  nvidia-ctk --version | head -1
fi

if ! command -v k3s >/dev/null 2>&1; then
  echo "== installing k3s (stable channel)"
  curl -sfL https://get.k3s.io -o /tmp/k3s-install.sh
  sudo INSTALL_K3S_CHANNEL=stable sh /tmp/k3s-install.sh --disable traefik --disable servicelb \
    --write-kubeconfig-mode 644
fi
k3s --version | head -1
for _ in $(seq 1 60); do kubectl get nodes 2>/dev/null | grep -q " Ready" && break; sleep 2; done
kubectl get nodes -o wide

if ! command -v helm >/dev/null 2>&1; then
  echo "== installing helm (official script, checksum-verified)"
  curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 -o /tmp/get-helm-3
  bash /tmp/get-helm-3 >/dev/null
fi
helm version --short

echo "== Gateway API Inference Extension CRDs $GAIE_VERSION (InferencePool)"
kubectl apply -f "https://github.com/kubernetes-sigs/gateway-api-inference-extension/releases/download/$GAIE_VERSION/v1-manifests.yaml" >/dev/null
kubectl get crd inferencepools.inference.networking.k8s.io -o name

if [ "$MODE" != "--cpu" ]; then
  echo "== NVIDIA runtime class and device plugin $DEVICE_PLUGIN_VERSION (time-slicing x2)"
  sudo grep -q nvidia /var/lib/rancher/k3s/agent/etc/containerd/config.toml \
    || { echo "k3s did not find the NVIDIA runtime; restarting k3s"; sudo systemctl restart k3s; sleep 15; }
  kubectl apply -f - <<'YAML'
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: nvidia
handler: nvidia
YAML
  # The chart only schedules on nodes labelled as having an NVIDIA GPU, normally by Node Feature
  # Discovery. One known node does not need NFD: label it directly.
  kubectl label node --all nvidia.com/gpu.present=true --overwrite >/dev/null
  helm repo add nvdp https://nvidia.github.io/k8s-device-plugin --force-update >/dev/null
  helm upgrade --install nvdp nvdp/nvidia-device-plugin --version "$DEVICE_PLUGIN_VERSION" \
    --namespace nvidia-device-plugin --create-namespace -f "$REPO/k8s/llmd/nvidia-device-plugin.values.yaml" --wait
  for _ in $(seq 1 60); do
    n=$(kubectl get node -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}' 2>/dev/null || true)
    [ -n "$n" ] && [ "$n" != "0" ] && break; sleep 2
  done
  echo "allocatable nvidia.com/gpu: $(kubectl get node -o jsonpath='{.items[0].status.allocatable.nvidia\.com/gpu}')"
fi
echo "k3s ready. kubeconfig: $KUBECONFIG"
