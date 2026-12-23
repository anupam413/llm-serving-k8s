#!/usr/bin/env bash
# The GPU comparison as one Nautilus (NRP) job: vLLM FP16, vLLM AWQ-INT4 and llama.cpp Q4_K_M (CUDA), one after
# another on the same GPU, each measured by the load generator in the same pod (nautilus/bench-job.yaml). It waits
# in the cluster's queue by itself, so the laptop can be off; results land on the shared volume and come back with
# fetch. Settings: nautilus/nrp.sh.
#
#   export NRP_NAMESPACE=<your namespace>
#   ./nautilus/run.sh submit                             # all three engines
#   ./nautilus/run.sh submit vllm-awq llamacpp-q4-cuda   # or some of them
#   ./nautilus/run.sh logs [RUN_ID]                      # follow the newest (or the named) run
#   ./nautilus/run.sh status
#   ./nautilus/run.sh gpus                               # free GPUs this job could get right now
#   ./nautilus/run.sh fetch                              # results into results/, logs into nautilus/logs/
#   ./nautilus/run.sh stop RUN_ID
set -euo pipefail
cd "$(dirname "$0")/.."

APP=servebench                    # Job label and results folder (state/servebench/ on the volume)
MAIN=bench                        # the container `logs` follows: the sidecar that measures the engines
TEMPLATE=nautilus/bench-job.yaml
CODE=("code.tgz:.")               # what the run's ConfigMap carries, key:directory
FORWARD=()                        # environment variables passed on to the job
SIDECARS=1                        # the template has a native sidecar (Kubernetes >= 1.29)
GPU_MIN_COMPUTE=8                 # what the job needs from a GPU: Ampere or newer, as tested (vLLM's AWQ kernels)
GPU_MIN_GB=15                     # and 15 GB: the 1.5B model in FP16 with room for the KV cache
POD_CPU=6                         # what the pod asks for while an engine runs: the engine (4) and the load generator
POD_MEM_GB=20                     # (2; 16 + 4 GiB). Init containers run one at a time, so their sum would overcount
ENGINES=(vllm-fp16 vllm-awq llamacpp-q4-cuda)   # in the order the job runs them, as in configs/sweep-nautilus.yaml

if [ "${1:-}" = submit ]; then
  for e in "${@:2}"; do
    [[ " ${ENGINES[*]} " == *" $e "* ]] || { echo "error: unknown engine '$e' (engines: ${ENGINES[*]})" >&2; exit 2; }
  done
fi
source nautilus/nrp.sh
nrp_main "$@"
