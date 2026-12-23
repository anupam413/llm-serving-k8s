"""Combine sweep runs of different endpoints into one run with one report.

Engines that cannot share a GPU (or that run on different nodes, as on Nautilus) are benchmarked one at a time,
each into its own run. Merging checks that the runs are comparable (same mode, workload and load levels), copies
each endpoint's per-request logs, merges the quantization checks (agreement is recomputed from the stored
answers) and writes a fresh report.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from servebench.quality import merge as merge_quality
from servebench.sweep import is_simulation


def _loads(summary: dict[str, Any]) -> list[list[float]]:
    key = "concurrency" if summary["mode"] == "closed" else "rate"
    return [[lv[key] for lv in r["levels"]] for r in summary["endpoints"].values()]


def merge_runs(run_dirs: list[Path], out: Path) -> Path:
    if len(run_dirs) < 2:
        raise ValueError("give at least two runs to merge")
    summaries = [json.loads((d / "summary.json").read_text(encoding="utf-8")) for d in run_dirs]
    first = summaries[0]
    for d, s in zip(run_dirs, summaries, strict=True):
        loads = _loads(s) + _loads(first)
        if s["mode"] != first["mode"] or s["workload"] != first["workload"] or any(x != loads[0] for x in loads):
            raise ValueError(f"{d} is not comparable with {run_dirs[0]}: different mode, workload or load levels")
    names = [n for s in summaries for n in s["endpoints"]]
    if len(names) != len(set(names)):
        raise ValueError(f"an endpoint appears in more than one run: {sorted(names)}")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} already exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)

    endpoints: dict[str, Any] = {}
    quality: dict[str, Any] | None = None
    for d, s in zip(run_dirs, summaries, strict=True):
        endpoints.update(s["endpoints"])
        for name in s["endpoints"]:
            if (d / name).is_dir():
                shutil.copytree(d / name, out / name)
        qpath = d / "quality.json"
        if qpath.exists():
            q = json.loads(qpath.read_text(encoding="utf-8"))
            quality = q if quality is None else merge_quality(quality, q)
    summary = {"run_id": out.name, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": first["mode"],
               "workload": first["workload"], "slo": first["slo"], "simulation": is_simulation(endpoints),
               "merged_from": [d.name for d in run_dirs], "endpoints": endpoints}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    if quality is not None:
        (out / "quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8", newline="\n")
    from servebench.report import write_report

    return write_report(out)
