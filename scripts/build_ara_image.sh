#!/usr/bin/env bash
# Build the Agentic Research Assistant image from the sibling repo and load it into the kind cluster.
set -euo pipefail
cd "$(dirname "$0")/.."
ARA_DIR="${ARA_DIR:-../agentic-research-assistant}"
CLUSTER="${CLUSTER:-llm-serving}"
[ -f "$ARA_DIR/Dockerfile" ] || { echo "no Dockerfile in $ARA_DIR (set ARA_DIR)" >&2; exit 1; }
docker build -t ara:local "$ARA_DIR"
if command -v kind >/dev/null 2>&1 && kind get clusters 2>/dev/null | grep -qx "$CLUSTER"; then
  kind load docker-image ara:local --name "$CLUSTER"
else
  echo "kind cluster '$CLUSTER' not found: push ara:local to a registry your cluster can pull from instead"
fi
