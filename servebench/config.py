"""Benchmark configuration (configs/sweep-*.yaml) and hardware pricing (configs/pricing.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class FakeServerConfig(BaseModel):
    """Latency model of a batching engine, served in-process for tests and dry runs."""

    ttft_ms: float = 40.0
    prefill_tps: float = 4000.0
    decode_tps: float = 40.0
    batch_slowdown: float = 0.08  # each extra active request slows every decode step by 8%
    max_batch: int = 8  # requests beyond this wait in a queue


class Endpoint(BaseModel):
    name: str
    engine: Literal["llamacpp", "vllm", "fake", "other"] = "other"
    quant: str = "unknown"  # e.g. q4_k_m, f16, awq-int4, fp16
    base_url: str = "http://localhost:8080/v1"
    model: str = "model"
    api_key: str = "none"
    hardware: str = "laptop-cpu"  # key into pricing.yaml
    extra_body: dict[str, Any] = Field(default_factory=dict)
    fake: FakeServerConfig | None = None  # start an in-process fake server for this endpoint


class Workload(BaseModel):
    input_tokens: int = 256
    output_tokens: int = 128
    requests_per_level: int = 32
    warmup_requests: int = 2
    seed: int = 7
    prompts_file: str | None = None  # JSONL with {"prompt": ...}; default = synthetic prompts
    temperature: float = 0.0
    ignore_eos: bool = True  # ask the engine to generate exactly output_tokens (llama.cpp and vLLM support it)


class SLO(BaseModel):
    ttft_p95_ms: float = 2000.0
    tpot_p95_ms: float = 200.0  # time per output token after the first


class SweepConfig(BaseModel):
    project_root: str = "."
    output_dir: str = "results"
    endpoints: list[Endpoint]
    workload: Workload = Field(default_factory=Workload)
    mode: Literal["closed", "open"] = "closed"
    concurrency: list[int] = Field(default_factory=lambda: [1, 2, 4, 8])  # closed loop
    rates: list[float] = Field(default_factory=list)  # open loop, requests per second (Poisson arrivals)
    slo: SLO = Field(default_factory=SLO)
    pricing_file: str = "configs/pricing.yaml"
    prometheus_url: str | None = None  # e.g. http://localhost:9090 (port-forwarded) to attach cluster metrics
    timeout_s: float = 600.0

    def path(self, *parts: str) -> Path:
        return Path(self.project_root).joinpath(*parts)


def load_sweep(path: str | Path) -> SweepConfig:
    path = Path(path)
    cfg = SweepConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    if cfg.project_root == ".":
        cfg.project_root = str(path.resolve().parent.parent)
    return cfg


def load_pricing(path: str | Path) -> dict[str, dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        return {}
    return (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("hardware", {})
