from __future__ import annotations

import pytest

from servebench.config import SLO
from servebench.cost import best_level, cost_per_million, cost_summary
from servebench.loadgen import RequestRecord
from servebench.metrics import summarize


def rec(i: int, ttft: float, e2e: float, tokens: int = 11, ok: bool = True) -> RequestRecord:
    return RequestRecord(idx=i, start=0.0, end=e2e, ttft=ttft if ok else None, itl=[0.1] * (tokens - 1),
                         output_tokens=tokens if ok else 0, prompt_tokens=100 if ok else 0, ok=ok,
                         error=None if ok else "HTTP 500: boom")


def test_tpot_definition():
    r = rec(0, ttft=0.5, e2e=1.5, tokens=11)
    assert r.tpot == pytest.approx(0.1)  # (1.5 - 0.5) / (11 - 1)


def test_summarize_throughput_percentiles_and_goodput():
    records = [rec(i, ttft=0.2, e2e=1.2) for i in range(9)] + [rec(9, ttft=3.0, e2e=4.0)]
    s = summarize(records, wall_s=10.0, slo=SLO(ttft_p95_ms=1000, tpot_p95_ms=200))
    assert s["ok"] == 10 and s["error_rate"] == 0
    assert s["output_tok_s"] == pytest.approx(11.0)  # 10 requests x 11 tokens / 10 s
    assert s["ttft_ms"]["p50"] == pytest.approx(200)
    assert s["goodput_rps"] == pytest.approx(0.9)  # the slow request misses the TTFT target
    assert s["slo_attainment"] == pytest.approx(0.9)
    assert s["meets_slo"] is False  # p95 TTFT is pulled above 1000 ms by the outlier


def test_errors_count_against_slo():
    records = [rec(0, 0.1, 1.1), rec(1, 0.1, 1.1, ok=False)]
    s = summarize(records, 2.0, SLO())
    assert s["error_rate"] == 0.5 and s["meets_slo"] is False and "HTTP 500: boom" in s["errors"]


def test_cost_per_million_formula():
    # 100 tok/s = 360,000 tok/h; at $3.60/h that is $10 per 1M tokens
    assert cost_per_million(100, 3.6) == pytest.approx(10.0)
    assert cost_per_million(100, 3.6, utilization=0.5) == pytest.approx(20.0)
    assert cost_per_million(0, 3.6) is None and cost_per_million(100, None) is None


def test_best_level_respects_slo():
    levels = [{"concurrency": 1, "output_tok_s": 10, "meets_slo": True, "ok": 5},
              {"concurrency": 4, "output_tok_s": 30, "meets_slo": True, "ok": 5},
              {"concurrency": 8, "output_tok_s": 45, "meets_slo": False, "ok": 5}]
    assert best_level(levels)["concurrency"] == 4
    assert best_level(levels, require_slo=False)["concurrency"] == 8
    c = cost_summary(levels, 3.6)
    assert c["at_slo"]["usd_per_1m_output_tokens"] == pytest.approx(3.6 / (30 * 3600) * 1e6)
    assert c["peak"]["concurrency"] == 8
