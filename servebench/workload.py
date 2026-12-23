"""Prompts for load tests: synthetic prompts with a controlled input length, or prompts from a JSONL file.
A fixed seed makes every engine see exactly the same requests in the same order."""

from __future__ import annotations

import json
import random
from pathlib import Path

from servebench.config import Workload

VOCAB = (
    "system model request latency throughput token batch cache memory server cluster node replica queue "
    "scheduler decode prefill attention layer weight quantization precision accuracy benchmark metric "
    "dashboard alert budget cost hour price user session context window prompt answer stream response "
    "error retry timeout capacity scale load traffic peak average median percentile tail engine kernel "
    "matrix vector compute bandwidth storage network region zone deploy rollout version release update "
    "monitor trace log sample report review plan team project goal result figure table summary detail"
).split()


def synthetic_prompt(input_tokens: int, rng: random.Random) -> str:
    """About 0.75 English words per token for typical BPE tokenizers."""
    words = max(8, int(input_tokens * 0.75))
    body = " ".join(rng.choice(VOCAB) for _ in range(words))
    return f"Write a detailed summary of the following notes.\n\n{body}"


def build_prompts(w: Workload, n: int, root: Path | None = None) -> list[str]:
    if w.prompts_file:
        path = Path(w.prompts_file)
        if root is not None and not path.is_absolute():
            path = root / path
        rows = [json.loads(ln)["prompt"] for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        rng = random.Random(w.seed)
        rng.shuffle(rows)
        return [rows[i % len(rows)] for i in range(n)]
    rng = random.Random(w.seed)
    return [synthetic_prompt(w.input_tokens, rng) for _ in range(n)]
