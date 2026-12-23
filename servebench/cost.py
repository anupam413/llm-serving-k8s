"""Cost per 1M output tokens.

    cost_per_1M = hourly_price / (output_tokens_per_second * 3600) * 1,000,000

The headline number uses the highest-throughput load level that still meets the latency SLO: running hotter
than that is cheaper per token but breaks the latency promise. The formula assumes the server is kept busy at
that throughput; idle time raises the real cost proportionally (divide by utilization).
"""

from __future__ import annotations

from typing import Any


def cost_per_million(output_tok_s: float, usd_per_hour: float | None, utilization: float = 1.0) -> float | None:
    if not usd_per_hour or output_tok_s <= 0 or utilization <= 0:
        return None
    return usd_per_hour / (output_tok_s * 3600 * utilization) * 1_000_000


def best_level(levels: list[dict[str, Any]], require_slo: bool = True) -> dict[str, Any] | None:
    pool = [lv for lv in levels if lv.get("meets_slo")] if require_slo else [lv for lv in levels if lv.get("ok")]
    return max(pool, key=lambda lv: lv["output_tok_s"], default=None)


def cost_summary(levels: list[dict[str, Any]], usd_per_hour: float | None) -> dict[str, Any]:
    at_slo, peak = best_level(levels, True), best_level(levels, False)

    def pick(lv: dict[str, Any] | None) -> dict[str, Any] | None:
        if lv is None:
            return None
        load = {k: lv[k] for k in ("concurrency", "rate") if k in lv}
        return {**load, "output_tok_s": lv["output_tok_s"],
                "usd_per_1m_output_tokens": cost_per_million(lv["output_tok_s"], usd_per_hour)}

    return {"usd_per_hour": usd_per_hour, "at_slo": pick(at_slo), "peak": pick(peak)}
