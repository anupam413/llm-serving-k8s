#!/usr/bin/env bash
# Create the local kind cluster and install the add-ons (Prometheus + Grafana, metrics-server, optional KEDA).
#   ./scripts/cluster_up.sh               # laptop
#   WITH_KEDA=1 ./scripts/cluster_up.sh   # also install KEDA (needed only for the vLLM ScaledObjects)
set -euo pipefail
cd "$(dirname "$0")/.."
CLUSTER="${CLUSTER:-llm-serving}"

need() { command -v "$1" >/dev/null 2>&1 || { echo "missing '$1': $2" >&2; exit 1; }; }
need docker  "install Docker Desktop and start it"
need kind    "https://kind.sigs.k8s.io/docs/user/quick-start/#installation (Windows: winget install Kubernetes.kind)"
need kubectl "https://kubernetes.io/docs/tasks/tools/"

if kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  echo "kind cluster '$CLUSTER' already exists"
else
  kind create cluster --name "$CLUSTER" --config cluster/kind-config.yaml
fi
kubectl config use-context "kind-$CLUSTER"
./scripts/install_addons.sh
