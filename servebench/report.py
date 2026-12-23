"""Write report.md (plus charts) for a sweep run directory. Also folds in quality.json (INT4 vs FP16 check)
and scaling.csv (replica timeline) when they are present in the same directory."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from servebench import charts


def _ms(v: float | None) -> str:
    return "n/a" if v is None else f"{v:,.0f}"


def _usd(v: float | None) -> str:
    return "n/a" if v is None else f"${v:,.2f}"


def render_report(run_dir: Path) -> str:
    s: dict[str, Any] = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    key = "concurrency" if s["mode"] == "closed" else "rate"
    w, slo = s["workload"], s["slo"]
    L: list[str] = [f"# LLM serving benchmark: run `{s['run_id']}`", ""]
    if s.get("simulation"):
        L += ["> **SIMULATION.** At least one endpoint is the in-process fake server, which implements a simple "
              "latency model. Its numbers test the harness; they are not measurements of a real engine.", ""]
    load = 'closed loop (fixed number of concurrent users)' if key == 'concurrency' else 'open loop (Poisson arrivals)'
    L += [f"- **Date:** {s['created']}",
          f"- **Load:** {load}, "
          f"{w['requests_per_level']} requests per level after {w['warmup_requests']} warm-up requests",
          f"- **Requests:** ~{w['input_tokens']} input tokens, {w['output_tokens']} output tokens "
          f"({'EOS ignored, so every request generates the same length' if w['ignore_eos'] else 'stops at EOS'}), "
          f"temperature {w['temperature']}",
          f"- **SLO:** p95 TTFT <= {slo['ttft_p95_ms']:g} ms and p95 TPOT <= {slo['tpot_p95_ms']:g} ms, no errors", ""]

    charts.throughput_vs_latency(s, run_dir / "throughput_vs_latency.png")
    charts.latency_vs_load(s, run_dir / "latency_vs_load.png")
    charts.cost_per_million(s, run_dir / "cost_per_1m.png")

    L += ["## Headline", "",
          "| Endpoint | Engine | Weights | Hardware | Best tok/s within SLO | USD / 1M output tokens |"
          " Peak tok/s (any latency) |", "|---|---|---|---|---:|---:|---:|"]
    for name, r in s["endpoints"].items():
        ep, c = r["endpoint"], r["cost"]
        at, peak = c.get("at_slo") or {}, c.get("peak") or {}
        L.append(f"| {name} | {ep['engine']} | {ep['quant']} | {ep['hardware']} | "
                 f"{at.get('output_tok_s', 'none'):} | {_usd(at.get('usd_per_1m_output_tokens'))} | "
                 f"{peak.get('output_tok_s', 'n/a')} |")
    L += ["", "![Throughput vs latency](throughput_vs_latency.png)", "", "![Latency under load](latency_vs_load.png)",
          "", "![Cost per 1M tokens](cost_per_1m.png)", ""]
    notes = {r["pricing_note"] for r in s["endpoints"].values() if r.get("pricing_note")}
    L += ["Cost per 1M output tokens = hourly price / (output tokens per second x 3600) x 1,000,000, taken at the "
          "highest-throughput level that meets the SLO, and assuming the server is kept that busy. Idle time "
          "raises the real cost in proportion.", ""]
    L += [f"- Pricing note: {n}" for n in sorted(notes)] + ([""] if notes else [])

    for name, r in s["endpoints"].items():
        L += [f"## {name}", "", f"| {key} | req/s | out tok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | "
              "e2e p95 (s) | errors | goodput (req/s) | SLO |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for lv in r["levels"]:
            L.append(f"| {lv[key]:g} | {lv['request_throughput']} | {lv['output_tok_s']} | "
                     f"{_ms(lv['ttft_ms']['p50'])} | "
                     f"{_ms(lv['ttft_ms']['p95'])} | {_ms(lv['tpot_ms']['p50'])} | {_ms(lv['tpot_ms']['p95'])} | "
                     f"{lv['e2e_s']['p95'] if lv['e2e_s']['p95'] is not None else 'n/a'} | {lv['error_rate']:.0%} | "
                     f"{lv['goodput_rps']} | {'yes' if lv['meets_slo'] else 'no'} |")
        errs = sorted({e for lv in r["levels"] for e in lv.get("errors", [])})
        if errs:
            L += ["", "Errors seen: " + "; ".join(f"`{e[:120]}`" for e in errs[:3])]
        cluster = [lv for lv in r["levels"] if lv.get("cluster")]
        if cluster:
            L += ["", "Cluster during each level (Prometheus, mean / max):", ""]
            for lv in cluster:
                parts = [f"{metric} {series}: {v['mean']}/{v['max']}" for metric, by in lv["cluster"].items()
                         for series, v in list(by.items())[:3]]
                L.append(f"- {key}={lv[key]:g}: " + "; ".join(parts))
        L.append("")

    qpath = run_dir / "quality.json"
    if qpath.exists():
        q = json.loads(qpath.read_text(encoding="utf-8"))
        L += ["## Quantization quality check", "",
              f"{q['n']} generated questions with known integer answers, greedy decoding.", "",
              "| Endpoint | Weights | Accuracy |", "|---|---|---:|"]
        L += [f"| {n} | {e['quant']} | {e['accuracy']:.1%} |" for n, e in q["endpoints"].items()]
        L.append("")
        if q["agreement"]:  # needs two endpoints or more
            L += ["Agreement between endpoints (same answer, right or wrong): "
                  + ", ".join(f"{k} {v:.1%}" for k, v in q["agreement"].items()), ""]

    spath = run_dir / "scaling.csv"
    if spath.exists():
        with spath.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            charts.replicas_timeline(rows, run_dir / "replicas.png")
            peak = {}
            for r in rows:
                peak[r["deployment"]] = max(peak.get(r["deployment"], 0), int(r["replicas"]))
            L += ["## Autoscaling", "", "![Replicas over time](replicas.png)", "",
                  "Peak replicas: " + ", ".join(f"{d} {n}" for d, n in sorted(peak.items())), ""]

    L += ["## Method notes", "",
          "- TTFT = time from sending the request to the first streamed content token. TPOT = (end-to-end - TTFT) / "
          "(output tokens - 1). ITL = every gap between streamed chunks.",
          "- Every endpoint gets the same prompts in the same order (fixed seed). Warm-up requests are not counted.",
          "- Goodput counts only requests that individually meet both latency targets.",
          "- One run per level: repeat the sweep and compare before drawing fine-grained conclusions.", ""]
    return "\n".join(L)


def write_report(run_dir: Path) -> Path:
    out = run_dir / "report.md"
    out.write_text(render_report(run_dir), encoding="utf-8", newline="\n")
    return out
