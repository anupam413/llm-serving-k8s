"""End to end with no model: fake engines -> load generator -> metrics -> cost -> charts -> report."""

from __future__ import annotations

import asyncio
import json

from servebench import fake_server
from servebench.config import Endpoint, FakeServerConfig, Workload, load_sweep
from servebench.loadgen import run_closed_loop
from servebench.sweep import run_sweep


def test_loadgen_against_fake_server():
    cfg = FakeServerConfig(ttft_ms=20, decode_tps=200, max_batch=4)
    w = Workload(output_tokens=8, requests_per_level=4, warmup_requests=0)
    with fake_server.running(cfg) as url:
        ep = Endpoint(name="f", base_url=url, model="fake")
        records, wall = asyncio.run(run_closed_loop(ep, ["hello world"] * 4, 2, w))
    assert all(r.ok for r in records), [r.error for r in records]
    assert all(r.output_tokens == 8 and r.prompt_tokens > 0 for r in records)
    assert all(r.ttft is not None and r.ttft >= 0.02 for r in records)
    assert all(len(r.itl) == 7 for r in records)
    assert wall > 0


def test_sweep_end_to_end(root, tmp_path):
    cfg = load_sweep(root / "configs" / "sweep-fake.yaml")
    cfg.output_dir = str(tmp_path / "results")
    cfg.concurrency = [1, 4]
    cfg.workload.requests_per_level = 8
    cfg.workload.output_tokens = 12
    run_dir = run_sweep(cfg, run_id="t")
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert s["simulation"] is True and set(s["endpoints"]) == {"fake-q4", "fake-f16"}
    for name, r in s["endpoints"].items():
        lv1, lv4 = r["levels"]
        assert lv1["error_rate"] == 0 and lv4["error_rate"] == 0, name
        assert lv4["output_tok_s"] > lv1["output_tok_s"] * 1.5, name  # batching raises throughput
        assert lv4["tpot_ms"]["p50"] > lv1["tpot_ms"]["p50"], name  # ...at the price of slower tokens
        assert r["cost"]["peak"]["usd_per_1m_output_tokens"] > 0
    q4, f16 = (s["endpoints"][n]["levels"][0]["output_tok_s"] for n in ("fake-q4", "fake-f16"))
    assert q4 > f16  # the faster latency model really is faster
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "SIMULATION" in report and "Cost per 1M" in report
    for png in ("throughput_vs_latency.png", "latency_vs_load.png", "cost_per_1m.png"):
        assert (run_dir / png).stat().st_size > 5000
    assert (run_dir / "fake-q4" / "level-4.jsonl").read_text(encoding="utf-8").count("\n") == 8


def test_merge_runs_of_endpoints_benchmarked_one_at_a_time(root, tmp_path):
    import pytest

    from servebench.merge import merge_runs

    cfg = load_sweep(root / "configs" / "sweep-fake.yaml")
    cfg.output_dir = str(tmp_path / "results")
    cfg.concurrency = [1, 2]
    cfg.workload.requests_per_level = 4
    cfg.workload.output_tokens = 6
    a = run_sweep(cfg, run_id="a", only=["fake-q4"])
    b = run_sweep(cfg, run_id="b", only=["fake-f16"])
    quality = {"n": 2, "seed": 7, "endpoints": {}, "agreement": {}}
    for d, name, answers in ((a, "fake-q4", [1, 2]), (b, "fake-f16", [1, 3])):
        q = {**quality, "endpoints": {name: {"quant": name, "accuracy": 0.5, "by_kind": {}}},
             "answers": {name: answers}}
        (d / "quality.json").write_text(json.dumps(q), encoding="utf-8")

    out = merge_runs([a, b], tmp_path / "results" / "merged").parent
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert set(s["endpoints"]) == {"fake-q4", "fake-f16"} and s["merged_from"] == ["a", "b"]
    assert (out / "fake-q4" / "level-2.jsonl").exists() and (out / "fake-f16" / "level-2.jsonl").exists()
    q = json.loads((out / "quality.json").read_text(encoding="utf-8"))
    assert q["agreement"] == {"fake-q4 vs fake-f16": 0.5}
    assert "fake-q4 vs fake-f16 50.0%" in (out / "report.md").read_text(encoding="utf-8")

    cfg.workload.output_tokens = 7  # a different workload is not comparable
    c = run_sweep(cfg, run_id="c", only=["fake-f16"])
    with pytest.raises(ValueError, match="not comparable"):
        merge_runs([a, c], tmp_path / "results" / "bad")
    with pytest.raises(ValueError, match="more than one run"):
        merge_runs([b, b], tmp_path / "results" / "dup")
