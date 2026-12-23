"""servebench command line: bench, sweep, report, quality, fake-server, watch-scaling, cost."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from servebench.config import SLO, Endpoint, FakeServerConfig, Workload, load_sweep

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Benchmark OpenAI-compatible LLM servers.")
console = Console()


def _latest(cfg_output: Path) -> Path:
    latest = cfg_output / "LATEST"
    if not latest.exists():
        raise typer.BadParameter(f"no run found under {cfg_output}")
    return cfg_output / latest.read_text(encoding="utf-8").strip()


@app.command()
def bench(base_url: str = typer.Option("http://localhost:8080/v1", help="OpenAI-compatible base URL"),
          model: str = "model", concurrency: list[int] = typer.Option([1, 4], "--concurrency", "-c"),
          requests: int = 16, input_tokens: int = 256, output_tokens: int = 128, api_key: str = "none") -> None:
    """Quick closed-loop test of one endpoint, printed as a table (nothing written to disk)."""
    from servebench.loadgen import run_closed_loop
    from servebench.metrics import summarize
    from servebench.workload import build_prompts

    ep = Endpoint(name="adhoc", base_url=base_url, model=model, api_key=api_key)
    w = Workload(input_tokens=input_tokens, output_tokens=output_tokens, requests_per_level=requests)
    prompts = build_prompts(w, requests)
    t = Table(title=f"{model} at {base_url}")
    for col in ("concurrency", "req/s", "out tok/s", "TTFT p50 ms", "TTFT p95 ms", "TPOT p95 ms", "errors"):
        t.add_column(col, justify="right")
    for c in concurrency:
        records, wall = asyncio.run(run_closed_loop(ep, prompts, c, w))
        s = summarize(records, wall, SLO())
        t.add_row(str(c), f"{s['request_throughput']:.2f}", f"{s['output_tok_s']:.1f}", str(s["ttft_ms"]["p50"]),
                  str(s["ttft_ms"]["p95"]), str(s["tpot_ms"]["p95"]), f"{s['error_rate']:.0%}")
    console.print(t)


@app.command()
def sweep(config: Path = typer.Option(..., "--config", "-c"),
          endpoint: list[str] = typer.Option(None, "--endpoint", "-e", help="only these endpoints (repeatable)"),
          run_id: str | None = None) -> None:
    """Run every endpoint at every load level of a sweep config; writes results/<run_id>/ with a report."""
    from servebench.sweep import run_sweep

    cfg = load_sweep(config)
    run_dir = run_sweep(cfg, run_id=run_id, only=endpoint or None, console=console)
    console.print(f"\nReport: {run_dir / 'report.md'}")


@app.command()
def report(run_dir: Path | None = typer.Argument(None), config: Path = typer.Option(None, "--config", "-c")) -> None:
    """Re-render report.md and charts for a run (default: the latest run of the config's output_dir)."""
    from servebench.report import write_report

    if run_dir is None:
        if config is None:
            raise typer.BadParameter("give a run directory or --config")
        cfg = load_sweep(config)
        run_dir = _latest(cfg.path(cfg.output_dir))
    console.print(f"Report: {write_report(run_dir)}")


@app.command()
def quality(config: Path = typer.Option(..., "--config", "-c"),
            endpoint: list[str] = typer.Option(None, "--endpoint", "-e"), n: int = 60,
            run_dir: Path | None = typer.Option(None, help="write quality.json here (default: latest run)")) -> None:
    """INT4 vs full precision: same generated questions, greedy decoding; accuracy and agreement."""
    from servebench.quality import evaluate
    from servebench.report import write_report

    cfg = load_sweep(config)
    eps = [e for e in cfg.endpoints if e.fake is None and (not endpoint or e.name in endpoint)]
    if not eps:
        raise typer.BadParameter("no real (non-fake) endpoint selected")
    res = evaluate(eps, n=n, timeout_s=cfg.timeout_s)
    for name, e in res["endpoints"].items():
        console.print(f"  {name:<18} {e['quant']:<10} accuracy {e['accuracy']:.1%}")
    for pair, v in res["agreement"].items():
        console.print(f"  agreement {pair}: {v:.1%}")
    target = run_dir or (_latest(cfg.path(cfg.output_dir)) if (cfg.path(cfg.output_dir) / "LATEST").exists() else None)
    if target is not None:
        (target / "quality.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        write_report(target)
        console.print(f"Saved to {target / 'quality.json'}")


@app.command()
def merge(run_dirs: list[Path] = typer.Argument(..., help="runs to combine, each with different endpoints"),
          out: Path = typer.Option(..., "--out", "-o", help="new run directory, e.g. results/gpu-a10")) -> None:
    """Combine runs of endpoints benchmarked one at a time into one run and one report."""
    from servebench.merge import merge_runs

    console.print(f"Report: {merge_runs(run_dirs, out)}")


@app.command("fake-server")
def fake_server_cmd(port: int = 8090, ttft_ms: float = 40.0, decode_tps: float = 40.0, max_batch: int = 8,
                    batch_slowdown: float = 0.08) -> None:
    """Serve the fake engine (a latency model, not a model) for dry runs: http://127.0.0.1:<port>/v1."""
    import uvicorn

    from servebench.fake_server import FakeEngine

    cfg = FakeServerConfig(ttft_ms=ttft_ms, decode_tps=decode_tps, max_batch=max_batch, batch_slowdown=batch_slowdown)
    uvicorn.run(FakeEngine(cfg).app(), host="127.0.0.1", port=port, log_level="warning")


@app.command("watch-scaling")
def watch_scaling(out: Path = typer.Option(Path("results/scaling.csv"), "--out", "-o"),
                  namespace: str = "llm-serving", interval: float = 5.0, duration: float = 900.0,
                  selector: str | None = None) -> None:
    """Poll deployment replica counts with kubectl while a load test runs; writes a CSV timeline."""
    from servebench.scaling import watch

    console.print(f"Watching deployments in {namespace} for {duration:g}s; writing {out}")
    console.print(f"{watch(out, namespace, interval, duration, selector)} rows written")


@app.command()
def cost(tok_s: float = typer.Option(..., help="sustained output tokens per second"),
         usd_per_hour: float = typer.Option(..., help="price of the machine per hour"),
         utilization: float = typer.Option(1.0, help="fraction of the hour the server is busy")) -> None:
    """Cost per 1M output tokens for a given throughput and hourly price."""
    from servebench.cost import cost_per_million

    v = cost_per_million(tok_s, usd_per_hour, utilization)
    console.print("n/a" if v is None else f"${v:,.4f} per 1M output tokens")


if __name__ == "__main__":
    app()
