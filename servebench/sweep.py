"""Run a benchmark sweep: every endpoint x every load level, then summarize, price, chart and report.

Layout of a run (results/<run_id>/):
    summary.json                 all levels of all endpoints, cost summary per endpoint
    <endpoint>/level-<n>.jsonl   one line per request (TTFT, inter-token gaps, tokens, errors)
    *.png, report.md             charts and the written report
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console

from servebench import fake_server
from servebench.config import Endpoint, SweepConfig, load_pricing
from servebench.cost import cost_summary
from servebench.loadgen import run_closed_loop, run_open_loop
from servebench.metrics import summarize
from servebench.prom import snapshot
from servebench.workload import build_prompts


def run_level(cfg: SweepConfig, ep: Endpoint, prompts: list[str], load: float) -> tuple[list, float]:
    if cfg.mode == "closed":
        return asyncio.run(run_closed_loop(ep, prompts, int(load), cfg.workload, cfg.timeout_s))
    return asyncio.run(run_open_loop(ep, prompts, float(load), cfg.workload, cfg.timeout_s))


def bench_endpoint(cfg: SweepConfig, ep: Endpoint, run_dir: Path, console: Console) -> list[dict[str, Any]]:
    loads: list[float] = list(cfg.concurrency) if cfg.mode == "closed" else list(cfg.rates)
    key = "concurrency" if cfg.mode == "closed" else "rate"
    prompts = build_prompts(cfg.workload, cfg.workload.requests_per_level, Path(cfg.project_root))
    out_dir = run_dir / ep.name
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = []
    for load in loads:
        t_start = time.time()
        records, wall = run_level(cfg, ep, prompts, load)
        t_end = time.time()
        level = {key: load, **summarize(records, wall, cfg.slo), "t_start": t_start, "t_end": t_end}
        if cfg.prometheus_url:
            level["cluster"] = snapshot(cfg.prometheus_url, t_start, t_end)
        with (out_dir / f"level-{load:g}.jsonl").open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r.to_dict()) + "\n")
        levels.append(level)
        ttft, tpot = level["ttft_ms"]["p95"], level["tpot_ms"]["p95"]
        console.print(f"  {ep.name:<18} {key}={load:<6g} out {level['output_tok_s']:>8.1f} tok/s   "
                      f"TTFT p95 {ttft if ttft is not None else float('nan'):>8.0f} ms   "
                      f"TPOT p95 {tpot if tpot is not None else float('nan'):>6.0f} ms   "
                      f"errors {level['error_rate']:.0%}   {'meets SLO' if level['meets_slo'] else 'misses SLO'}")
    return levels


def is_simulation(results: dict[str, Any]) -> bool:
    return any(r["endpoint"]["engine"] == "fake" or r["endpoint"]["fake"] for r in results.values())


def run_sweep(cfg: SweepConfig, run_id: str | None = None, only: list[str] | None = None,
              console: Console | None = None) -> Path:
    console = console or Console()
    run_id = run_id or time.strftime("%Y%m%d-%H%M%S")
    run_dir = cfg.path(cfg.output_dir, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    pricing = load_pricing(cfg.path(cfg.pricing_file))
    endpoints = [e for e in cfg.endpoints if not only or e.name in only]
    if not endpoints:
        raise ValueError(f"no endpoint matches {only}")
    results: dict[str, Any] = {}
    for ep in endpoints:
        with contextlib.ExitStack() as stack:
            if ep.fake is not None:
                ep = ep.model_copy(update={"base_url": stack.enter_context(fake_server.running(ep.fake))})
            console.print(f"[bold]{ep.name}[/] ({ep.engine}, {ep.quant}) at {ep.base_url}")
            levels = bench_endpoint(cfg, ep, run_dir, console)
        price = (pricing.get(ep.hardware) or {}).get("usd_per_hour")
        results[ep.name] = {"endpoint": ep.model_dump(exclude={"api_key"}), "levels": levels,
                            "cost": cost_summary(levels, price),
                            "pricing_note": (pricing.get(ep.hardware) or {}).get("note")}
    summary = {"run_id": run_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": cfg.mode,
               "workload": cfg.workload.model_dump(), "slo": cfg.slo.model_dump(),
               "simulation": is_simulation(results), "endpoints": results}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (cfg.path(cfg.output_dir) / "LATEST").write_text(run_id, encoding="utf-8")
    from servebench.report import write_report

    write_report(run_dir)
    return run_dir
