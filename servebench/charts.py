"""Static report charts (PNG, light mode) in a validated reference palette. Endpoints keep a fixed color in
every chart (assigned in config order, never by rank) and are labeled directly as well as in the legend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2 = "#191919", "#666666"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.dpi": 160, "savefig.bbox": "tight", "legend.frameon": False,
})


def _colors(names: list[str]) -> dict[str, str]:
    return {n: SERIES[i % len(SERIES)] for i, n in enumerate(names)}


def _load_key(summary: dict[str, Any]) -> tuple[str, str]:
    return ("concurrency", "Concurrent requests") if summary["mode"] == "closed" else ("rate", "Arrival rate (req/s)")


def _stamp(fig: plt.Figure, summary: dict[str, Any]) -> None:
    if summary.get("simulation"):
        fig.text(0.99, 0.99, "SIMULATION (fake server)", ha="right", va="top", fontsize=9, color=INK_2,
                 fontweight="bold")


def _finish(ax: plt.Axes, fig: plt.Figure, out: Path) -> Path:
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def throughput_vs_latency(summary: dict[str, Any], out: Path) -> Path:
    """Output tokens/s against p95 TTFT, one line per endpoint, points = load levels; SLO as a reference line."""
    eps = summary["endpoints"]
    colors = _colors(list(eps))
    key, _ = _load_key(summary)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for name, r in eps.items():
        pts = [(lv["output_tok_s"], lv["ttft_ms"]["p95"], lv[key]) for lv in r["levels"] if lv["ttft_ms"]["p95"]]
        if not pts:
            continue
        xs, ys, loads = zip(*pts, strict=True)
        ax.plot(xs, ys, color=colors[name], linewidth=2, marker="o", markersize=7, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label=name)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9,
                    color=INK)
        ax.annotate(f"{key[0]}={loads[-1]:g}", (xs[-1], ys[-1]), xytext=(6, -12), textcoords="offset points",
                    fontsize=8, color=INK_2)
    slo = summary["slo"]["ttft_p95_ms"]
    ax.axhline(slo, color=INK_2, linewidth=1, linestyle="--")
    ax.annotate(f"SLO: p95 TTFT {slo:g} ms", (0, slo), xycoords=("axes fraction", "data"), xytext=(4, 4),
                textcoords="offset points", fontsize=8, color=INK_2)
    ax.set_xlabel("Output throughput (tokens/s)")
    ax.set_ylabel("p95 time to first token (ms)")
    ax.set_title("Throughput vs. latency as load increases")
    ax.set_ylim(bottom=0)
    ax.set_xlim(left=0)
    if len(eps) > 1:
        ax.legend(loc="upper left", fontsize=9)
    _stamp(fig, summary)
    return _finish(ax, fig, out)


def latency_vs_load(summary: dict[str, Any], out: Path) -> Path:
    """Small multiples: p95 TTFT and p95 TPOT against load (two panels, each with its own scale)."""
    eps = summary["endpoints"]
    colors = _colors(list(eps))
    key, label = _load_key(summary)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = [("ttft_ms", "p95 time to first token (ms)", summary["slo"]["ttft_p95_ms"]),
              ("tpot_ms", "p95 time per output token (ms)", summary["slo"]["tpot_p95_ms"])]
    for ax, (metric, title, slo) in zip(axes, panels, strict=True):
        for name, r in eps.items():
            pts = [(lv[key], lv[metric]["p95"]) for lv in r["levels"] if lv[metric]["p95"] is not None]
            if pts:
                xs, ys = zip(*pts, strict=True)
                ax.plot(xs, ys, color=colors[name], linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                        label=name)
                ax.annotate(name, (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points", va="center",
                            fontsize=8, color=INK)
        ax.axhline(slo, color=INK_2, linewidth=1, linestyle="--")
        ax.annotate("SLO", (0, slo), xycoords=("axes fraction", "data"), xytext=(4, 3), textcoords="offset points",
                    fontsize=8, color=INK_2)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(label)
        ax.set_ylim(bottom=0)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    if len(eps) > 1:
        axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Latency under load", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    _stamp(fig, summary)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def cost_per_million(summary: dict[str, Any], out: Path) -> Path:
    """USD per 1M output tokens at the best load level that meets the SLO (one measure, one hue)."""
    eps = summary["endpoints"]
    names = list(eps)
    vals = [((r["cost"] or {}).get("at_slo") or {}).get("usd_per_1m_output_tokens") for r in eps.values()]
    fig, ax = plt.subplots(figsize=(7.2, 0.6 * len(names) + 1.4))
    y = list(range(len(names)))[::-1]
    top = max([v for v in vals if v] or [1.0])
    ax.barh(y, [v or 0 for v in vals], height=0.55, color=SERIES[0])
    for yi, v, name in zip(y, vals, names, strict=True):
        note = "no level met the SLO or no price set" if v is None else f"${v:,.2f}"
        hw = eps[name]["endpoint"]["hardware"]
        ax.text((v or 0) + top * 0.02, yi, f"{note}  ({hw})", va="center", fontsize=9, color=INK if v else INK_2)
    ax.set_yticks(y, names)
    ax.set_xlim(0, top * 1.6)
    ax.set_xlabel("USD per 1M output tokens (at the highest-throughput level within the SLO)")
    ax.set_title("Cost per 1M output tokens")
    _stamp(fig, summary)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def replicas_timeline(rows: list[dict[str, Any]], out: Path) -> Path:
    """Replica count of each deployment over time, from `servebench watch-scaling`."""
    deployments = sorted({r["deployment"] for r in rows})
    colors = _colors(deployments)
    t0 = min(float(r["t"]) for r in rows)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for d in deployments:
        pts = sorted((float(r["t"]) - t0, int(r["replicas"])) for r in rows if r["deployment"] == d)
        xs, ys = zip(*pts, strict=True)
        ax.step(xs, ys, where="post", color=colors[d], linewidth=2, label=d)
        ax.annotate(d, (xs[-1], ys[-1]), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("Seconds since the watch started")
    ax.set_ylabel("Replicas")
    ax.set_title("Autoscaling: replicas over time")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.set_ylim(bottom=0)
    if len(deployments) > 1:
        ax.legend(loc="upper left", fontsize=8)
    return _finish(ax, fig, out)
