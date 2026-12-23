#!/usr/bin/env bash
# Deploy an overlay, or a single variant (handy on a one-GPU machine: one server at a time).
#   ./scripts/deploy.sh laptop | laptop-assistant | gpu
#   ./scripts/deploy.sh variant vllm-fp16          # base namespace + that variant only
set -euo pipefail
cd "$(dirname "$0")/.."
if [ "${1:-}" = "variant" ]; then
  [ -n "${2:-}" ] || { echo "usage: $0 variant <$(ls k8s/variants | tr '\n' ' ')>" >&2; exit 2; }
  kubectl apply -k k8s/base
  kubectl apply -k "k8s/variants/$2"
else
  overlay="${1:-laptop}"
  [ -d "k8s/overlays/$overlay" ] || { echo "unknown overlay '$overlay': $(ls k8s/overlays | tr '\n' ' ')" >&2; exit 2; }
  if grep -q "assistant" "k8s/overlays/$overlay/kustomization.yaml" && command -v kind >/dev/null 2>&1; then
    docker image inspect ara:local >/dev/null 2>&1 || echo "note: image ara:local not found; run ./scripts/build_ara_image.sh first"
  fi
  kubectl apply -k "k8s/overlays/$overlay"
fi
echo "waiting for rollouts (the first start downloads the model, which can take several minutes)..."
for d in $(kubectl -n llm-serving get deploy -o name); do
  kubectl -n llm-serving rollout status "$d" --timeout=30m
done
kubectl -n llm-serving get pods,svc,hpa -o wide
