#!/usr/bin/env bash
# Forward Prometheus (localhost:9090) and Grafana (localhost:3000), plus any GPU-variant services present.
# Ctrl-C stops all forwards. On the laptop overlays the model servers and ARA use NodePorts instead
# (q4 :30081, f16 :30082, ara :30080) because a port-forward sends all traffic to one pod.
set -uo pipefail
pids=()
cleanup() { kill "${pids[@]}" 2>/dev/null; }
trap cleanup EXIT INT TERM
forward() {  # namespace service local:remote
  if kubectl -n "$1" get svc "$2" >/dev/null 2>&1; then
    kubectl -n "$1" port-forward "svc/$2" "$3" >/dev/null 2>&1 &
    pids+=($!)
    echo "  $2 -> http://localhost:${3%%:*}"
  fi
}
forward monitoring kps-prometheus 9090:9090
forward monitoring kps-grafana 3000:80
forward llm-serving vllm-fp16 8001:8000
forward llm-serving vllm-awq 8002:8000
forward llm-serving llamacpp-q4-cuda 8083:8080
echo "Grafana login: admin / \$(kubectl -n monitoring get secret kps-grafana -o jsonpath='{.data.admin-password}' | base64 -d)"
wait
