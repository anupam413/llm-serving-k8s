"""Async load generator for OpenAI-compatible streaming endpoints (llama.cpp server, vLLM, Ollama, ...).

Per request it records time to first token (TTFT), every inter-token gap (ITL), end-to-end latency and token
counts (from the server's usage block when available, else from the number of streamed chunks).

  closed loop: N workers each send the next request as soon as their previous one finishes (concurrency N)
  open loop:   requests arrive as a Poisson process at a fixed rate, whatever the server's speed
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import asdict, dataclass, field

import httpx

from servebench.config import Endpoint, Workload


@dataclass
class RequestRecord:
    idx: int
    start: float = 0.0  # seconds since the level started
    end: float = 0.0
    ttft: float | None = None
    itl: list[float] = field(default_factory=list)
    output_tokens: int = 0
    prompt_tokens: int = 0
    ok: bool = False
    error: str | None = None

    @property
    def e2e(self) -> float:
        return self.end - self.start

    @property
    def tpot(self) -> float | None:
        """Mean time per output token after the first one."""
        if self.ttft is None or self.output_tokens < 2:
            return None
        return (self.e2e - self.ttft) / (self.output_tokens - 1)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["e2e"], d["tpot"] = self.e2e, self.tpot
        return d


def request_body(ep: Endpoint, prompt: str, w: Workload) -> dict:
    body = {"model": ep.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": w.output_tokens,
            "temperature": w.temperature, "stream": True, "stream_options": {"include_usage": True}}
    if w.ignore_eos:
        body["ignore_eos"] = True
    return {**body, **ep.extra_body}


async def stream_request(client: httpx.AsyncClient, ep: Endpoint, prompt: str, w: Workload, idx: int,
                         t_zero: float) -> RequestRecord:
    rec = RequestRecord(idx=idx, start=time.perf_counter() - t_zero)
    t0 = time.perf_counter()
    last = t0
    chunks = 0
    headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key and ep.api_key != "none" else {}
    try:
        async with client.stream("POST", f"{ep.base_url.rstrip('/')}/chat/completions",
                                 json=request_body(ep, prompt, w), headers=headers) as resp:
            if resp.status_code != 200:
                rec.error = f"HTTP {resp.status_code}: {(await resp.aread()).decode(errors='replace')[:200]}"
            else:
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    obj = json.loads(data)
                    if usage := obj.get("usage"):
                        rec.output_tokens = int(usage.get("completion_tokens") or 0)
                        rec.prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    choices = obj.get("choices") or []
                    if choices and (choices[0].get("delta") or {}).get("content"):
                        now = time.perf_counter()
                        if rec.ttft is None:
                            rec.ttft = now - t0
                        else:
                            rec.itl.append(now - last)
                        last = now
                        chunks += 1
                rec.ok = rec.ttft is not None
                rec.output_tokens = rec.output_tokens or chunks
                if not rec.ok:
                    rec.error = "stream ended without any token"
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        rec.error = f"{type(exc).__name__}: {exc}"
    rec.end = time.perf_counter() - t_zero
    return rec


async def _warmup(client: httpx.AsyncClient, ep: Endpoint, prompts: list[str], w: Workload) -> None:
    for i in range(w.warmup_requests):
        await stream_request(client, ep, prompts[i % len(prompts)], w, -1, time.perf_counter())


async def run_closed_loop(ep: Endpoint, prompts: list[str], concurrency: int, w: Workload,
                          timeout_s: float = 600.0) -> tuple[list[RequestRecord], float]:
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        await _warmup(client, ep, prompts, w)
        queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        for item in enumerate(prompts):
            queue.put_nowait(item)
        records: list[RequestRecord] = []
        t_zero = time.perf_counter()

        async def worker() -> None:
            while True:
                try:
                    i, prompt = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                records.append(await stream_request(client, ep, prompt, w, i, t_zero))

        await asyncio.gather(*(worker() for _ in range(max(1, concurrency))))
        wall = time.perf_counter() - t_zero
    return sorted(records, key=lambda r: r.idx), wall


async def run_open_loop(ep: Endpoint, prompts: list[str], rate_rps: float, w: Workload,
                        timeout_s: float = 600.0) -> tuple[list[RequestRecord], float]:
    rng = random.Random(w.seed)
    limits = httpx.Limits(max_connections=512, max_keepalive_connections=64)
    async with httpx.AsyncClient(timeout=timeout_s, limits=limits) as client:
        await _warmup(client, ep, prompts, w)
        t_zero = time.perf_counter()
        tasks = []
        for i, prompt in enumerate(prompts):
            tasks.append(asyncio.create_task(stream_request(client, ep, prompt, w, i, t_zero)))
            await asyncio.sleep(rng.expovariate(rate_rps))
        records = list(await asyncio.gather(*tasks))
        wall = time.perf_counter() - t_zero
    return records, wall
