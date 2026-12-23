#!/usr/bin/env bash
# Delete the kind cluster (models cached in its PVCs are deleted with it).
set -euo pipefail
kind delete cluster --name "${CLUSTER:-llm-serving}"
