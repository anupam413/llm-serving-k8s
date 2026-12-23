"""Turn request records into serving metrics: throughput, TTFT, TPOT, ITL, end-to-end latency, goodput."""

from __future__ import annotations

from typing import Any

import numpy as np

from servebench.config import SLO
from servebench.loadgen import RequestRecord


def dist(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "p50": None, "p90": None, "p95": None, "p99": None}
    a = np.asarray(values, dtype=float)
    return {"mean": round(float(a.mean()), 3), **{f"p{q}": round(float(np.percentile(a, q)), 3)
                                                  for q in (50, 90, 95, 99)}}


def summarize(records: list[RequestRecord], wall_s: float, slo: SLO) -> dict[str, Any]:
    ok = [r for r in records if r.ok]
    out_tok = sum(r.output_tokens for r in ok)
    in_tok = sum(r.prompt_tokens for r in ok)
    ttft_ms = [r.ttft * 1000 for r in ok if r.ttft is not None]
    tpot_ms = [r.tpot * 1000 for r in ok if r.tpot is not None]
    itl_ms = [x * 1000 for r in ok for x in r.itl]
    within = [r for r in ok if (r.ttft or 0) * 1000 <= slo.ttft_p95_ms and (r.tpot or 0) * 1000 <= slo.tpot_p95_ms]
    ttft, tpot = dist(ttft_ms), dist(tpot_ms)
    wall = max(wall_s, 1e-9)
    return {
        "requests": len(records), "ok": len(ok), "error_rate": round(1 - len(ok) / max(1, len(records)), 4),
        "errors": sorted({r.error for r in records if r.error})[:5],
        "wall_s": round(wall_s, 3),
        "request_throughput": round(len(ok) / wall, 4),
        "output_tok_s": round(out_tok / wall, 2),
        "total_tok_s": round((out_tok + in_tok) / wall, 2),
        "mean_output_tokens": round(out_tok / len(ok), 1) if ok else 0,
        "mean_prompt_tokens": round(in_tok / len(ok), 1) if ok else 0,
        "ttft_ms": ttft, "tpot_ms": tpot, "itl_ms": dist(itl_ms), "e2e_s": dist([r.e2e for r in ok]),
        "goodput_rps": round(len(within) / wall, 4),
        "slo_attainment": round(len(within) / max(1, len(records)), 4),
        "meets_slo": bool(ok) and (ttft["p95"] or 0) <= slo.ttft_p95_ms and (tpot["p95"] or 0) <= slo.tpot_p95_ms
                     and len(ok) == len(records),
    }
