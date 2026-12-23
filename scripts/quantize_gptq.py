"""Quantize a Hugging Face model to INT4 weights (W4A16, GPTQ) with llm-compressor, for serving with vLLM.

The vllm-awq variant uses Qwen's published AWQ checkpoint. Use this script to quantize a model that has
no published INT4 version, or to compare your own GPTQ run with the official AWQ one. Needs a CUDA GPU.

    pip install llmcompressor
    python scripts/quantize_gptq.py --model Qwen/Qwen2.5-1.5B-Instruct --out models/qwen2.5-1.5b-instruct-w4a16

Then point a vLLM variant at it: upload the folder to a Hugging Face repo (MODEL_ID=<your-repo>) or mount
it into the pod and set MODEL_ID to the mounted path. vLLM reads the compressed-tensors format directly.
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="models/qwen2.5-1.5b-instruct-w4a16")
    ap.add_argument("--dataset", default="open_platypus", help="calibration dataset known to llm-compressor")
    ap.add_argument("--samples", type=int, default=256, help="calibration samples")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    args = ap.parse_args()

    try:
        from llmcompressor import oneshot
    except ImportError:  # older releases
        from llmcompressor.transformers import oneshot
    from llmcompressor.modifiers.quantization import GPTQModifier

    recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
    oneshot(model=args.model, dataset=args.dataset, recipe=recipe, output_dir=args.out,
            max_seq_length=args.max_seq_len, num_calibration_samples=args.samples)
    print(f"saved INT4 (W4A16) model to {args.out}")


if __name__ == "__main__":
    main()
