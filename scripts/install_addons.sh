#!/usr/bin/env bash
# Install the cluster add-ons into the current kubectl context (kind, or a cloud GPU cluster):
#   kube-prometheus-stack (Prometheus, Grafana, kube-state-metrics), metrics-server (for the CPU HPA),
#   and KEDA when WITH_KEDA=1 (queue-depth autoscaling for vLLM).
set -euo pipefail
cd "$(dirname "$0")/.."
command -v helm >/dev/null 2>&1 || { echo "missing 'helm': https://helm.sh/docs/intro/install/ (Windows: winget install Helm.Helm)" >&2; exit 1; }

helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null
helm repo add metrics-server https://kubernetes-sigs.github.io/metrics-server/ >/dev/null
helm repo add kedacore https://kedacore.github.io/charts >/dev/null
helm repo update >/dev/null

echo "installing kube-prometheus-stack (release kps, namespace monitoring)..."
helm upgrade --install kps prometheus-community/kube-prometheus-stack \
  --namespace monitoring --create-namespace \
  -f cluster/helm/kube-prometheus-stack.yaml --wait --timeout 15m

if ! kubectl get apiservice v1beta1.metrics.k8s.io >/dev/null 2>&1; then
  echo "installing metrics-server..."
  # --kubelet-insecure-tls: kind's kubelets use self-signed certificates. Do not use this flag in production.
  helm upgrade --install metrics-server metrics-server/metrics-server \
    --namespace kube-system --set 'args={--kubelet-insecure-tls}' --wait
fi

if [ "${WITH_KEDA:-0}" = "1" ]; then
  echo "installing KEDA..."
  helm upgrade --install keda kedacore/keda --namespace keda --create-namespace --wait
fi
echo "add-ons ready"
