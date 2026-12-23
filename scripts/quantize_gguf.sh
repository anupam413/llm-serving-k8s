#!/usr/bin/env bash
# Make your own GGUF files instead of downloading them, and measure what quantization costs in perplexity.
# Uses llama.cpp's "full" image, which bundles convert_hf_to_gguf.py, llama-quantize and llama-perplexity.
#   pip install -U "huggingface_hub[cli]"
#   ./scripts/quantize_gguf.sh Qwen/Qwen2.5-1.5B-Instruct
# Writes models/<name>-f16.gguf, models/<name>-q4_k_m.gguf and models/perplexity.txt.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
NAME="$(basename "$REPO" | tr '[:upper:]' '[:lower:]')"
IMAGE="ghcr.io/ggml-org/llama.cpp:full"
mkdir -p models
[ -d "models/$NAME" ] || huggingface-cli download "$REPO" --local-dir "models/$NAME"
docker run --rm -v "$PWD/models:/models" "$IMAGE" --convert "/models/$NAME" --outtype f16 --outfile "/models/$NAME-f16.gguf"
docker run --rm -v "$PWD/models:/models" "$IMAGE" --quantize "/models/$NAME-f16.gguf" "/models/$NAME-q4_k_m.gguf" Q4_K_M

# Perplexity on WikiText-2 (lower is better). The gap between the two files is the quality cost of Q4_K_M.
if [ ! -f models/wiki.test.raw ]; then
  curl -fL -o models/wikitext-2-raw-v1.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
  (cd models && unzip -o -j wikitext-2-raw-v1.zip "wikitext-2-raw/wiki.test.raw")
fi
: > models/perplexity.txt
for q in f16 q4_k_m; do
  echo "== $q" | tee -a models/perplexity.txt
  docker run --rm -v "$PWD/models:/models" "$IMAGE" --perplexity -m "/models/$NAME-$q.gguf" \
    -f /models/wiki.test.raw --chunks 40 -t "$(nproc 2>/dev/null || echo 4)" 2>&1 | grep -E "Final estimate|PPL" | tail -1 \
    | tee -a models/perplexity.txt
done
