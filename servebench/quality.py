"""Does INT4 quantization hurt quality? Ask the full-precision and the quantized endpoint the same questions
with greedy decoding and compare.

  accuracy   on generated questions with known integer answers (arithmetic, comparisons, sequences, units)
  agreement  how often two endpoints give the same answer, which catches drift even where both are wrong

This is a quick smoke test. For a fuller picture also run llama.cpp's perplexity tool on both GGUF files
(scripts/quantize_gguf.sh) or a task benchmark that matters for your use case.
"""

from __future__ import annotations

import random
import re
from itertools import combinations
from typing import Any

import httpx

from servebench.config import Endpoint


def make_questions(n: int = 60, seed: int = 7) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            a, b = rng.randint(100, 999), rng.randint(100, 999)
            q, ans = f"What is {a} + {b}?", a + b
        elif kind == 1:
            a, b = rng.randint(12, 99), rng.randint(3, 9)
            q, ans = f"What is {a} times {b}?", a * b
        elif kind == 2:
            a, b = rng.sample(range(1000, 9999), 2)
            q, ans = f"Which number is larger, {a} or {b}?", max(a, b)
        elif kind == 3:
            start, step = rng.randint(1, 50), rng.randint(2, 12)
            seq = [start + step * k for k in range(4)]
            q, ans = f"What is the next number in the sequence {', '.join(map(str, seq))}?", start + step * 4
        else:
            h = rng.randint(2, 30)
            q, ans = f"How many minutes are there in {h} hours?", h * 60
        out.append({"id": f"q{i:03d}", "kind": ["add", "mul", "compare", "sequence", "units"][kind],
                    "prompt": f"{q} Reply with the number only.", "answer": ans})
    return out


def extract_number(text: str) -> int | None:
    m = re.search(r"-?\d[\d,]*", text or "")
    return int(m.group(0).replace(",", "")) if m else None


def ask(client: httpx.Client, ep: Endpoint, prompt: str) -> str:
    body = {"model": ep.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16,
            "temperature": 0.0, **ep.extra_body}
    headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key and ep.api_key != "none" else {}
    r = client.post(f"{ep.base_url.rstrip('/')}/chat/completions", json=body, headers=headers)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def evaluate(endpoints: list[Endpoint], n: int = 60, seed: int = 7, timeout_s: float = 120.0,
             transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    questions = make_questions(n, seed)
    answers: dict[str, list[int | None]] = {}
    per_endpoint: dict[str, Any] = {}
    with httpx.Client(timeout=timeout_s, transport=transport) as client:
        for ep in endpoints:
            got = [extract_number(ask(client, ep, q["prompt"])) for q in questions]
            answers[ep.name] = got
            by_kind: dict[str, list[bool]] = {}
            for q, a in zip(questions, got, strict=True):
                by_kind.setdefault(q["kind"], []).append(a == q["answer"])
            per_endpoint[ep.name] = {
                "quant": ep.quant, "accuracy": sum(a == q["answer"] for q, a in zip(questions, got, strict=True)) / n,
                "by_kind": {k: sum(v) / len(v) for k, v in by_kind.items()},
            }
    return {"n": n, "seed": seed, "endpoints": per_endpoint, "answers": answers, "agreement": agreement_of(answers, n)}


def agreement_of(answers: dict[str, list[int | None]], n: int) -> dict[str, float]:
    return {f"{a} vs {b}": sum(x == y for x, y in zip(answers[a], answers[b], strict=True)) / n
            for a, b in combinations(answers, 2)}


def merge(prev: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Combine checks of endpoints that ran at different times (one engine per GPU at a time) on the same questions.
    Agreement is recomputed over all endpoints from the stored answers."""
    for q in (prev, new):
        if (q.get("n"), q.get("seed")) != (new["n"], new["seed"]) or "answers" not in q:
            raise ValueError("quality checks used different questions (n or seed) or lack stored answers: rerun them")
    answers = {**prev["answers"], **new["answers"]}
    return {"n": new["n"], "seed": new["seed"], "endpoints": {**prev["endpoints"], **new["endpoints"]},
            "answers": answers, "agreement": agreement_of(answers, new["n"])}
