"""Drives the GPU comparison inside the Nautilus Job (nautilus/bench-job.yaml).

It runs as the pod's native sidecar. The engines are the pod's init containers: Kubernetes starts them one at a time,
in order, each with the pod's one GPU to itself. For each engine this script waits until its server answers on
localhost, runs the load sweep and the quality check against it, and leaves a marker in the engine's results folder
on the shared volume. The engine's container sees the marker, stops its server and exits, and the next engine
starts. At the end it merges the runs into one report.

Markers, in results/<RUN_ID>-<engine>/:
  DONE     measured. A retry of the pod skips the engine.
  SKIPPED  not measured (not chosen, never ready, the server exited, or the sweep failed); the reason is inside.
results/<RUN_ID>.finished holds the summary the Job's main container prints when everything is over.

    python nautilus/engines.py configs/sweep-nautilus.yaml RUN_ID [ENGINE ...] [--ready-file F] [--once]

A sidecar must not exit, or Kubernetes restarts it, so after the summary it idles until the pod ends; --once returns
instead (tests). --ready-file is touched once the engines that were not chosen are marked: the pod's startup probe
waits for it, so no engine starts before. ENGINE_START_TIMEOUT_S (default 5400) bounds the wait for each server:
a node's first start pulls the image and downloads the weights. QUALITY_N sets the number of quality questions.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from servebench.config import load_sweep

START_TIMEOUT_S = float(os.environ.get("ENGINE_START_TIMEOUT_S", "5400"))
QUALITY_N = os.environ.get("QUALITY_N", "60")
SERVEBENCH = [sys.executable, "-c", "from servebench.cli import app; app()"]
_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # localhost only: never through a proxy


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def healthy(base_url: str) -> bool:
    url = base_url.rstrip("/").removesuffix("/v1") + "/health"
    try:
        with _direct.open(url, timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


def mark(folder: Path, name: str, text: str = "") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text + "\n", encoding="utf-8")


def reason(folder: Path) -> str:
    return (folder / "SKIPPED").read_text(encoding="utf-8").strip()


def wait_ready(name: str, base_url: str, folder: Path) -> bool:
    """True once the server answers; False if the engine was marked SKIPPED meanwhile or never became ready."""
    start = time.monotonic()
    while not healthy(base_url):
        if (folder / "SKIPPED").exists():  # its container gave up (the server exited)
            return False
        if time.monotonic() - start > START_TIMEOUT_S:
            mark(folder, "SKIPPED", f"the server did not answer within {START_TIMEOUT_S / 60:.0f} min")
            return False
        time.sleep(5)
    log(f"{name}: ready after {(time.monotonic() - start) / 60:.1f} min, measuring")
    return True


def measure(config: str, run_id: str, name: str, folder: Path) -> None:
    subprocess.run([*SERVEBENCH, "sweep", "-c", config, "-e", name, "--run-id", f"{run_id}-{name}"], check=True)
    subprocess.run([*SERVEBENCH, "quality", "-c", config, "-e", name, "--n", QUALITY_N, "--run-dir", str(folder)],
                   check=True)


def headline(report: Path) -> str:
    """The report's Headline table, for the log."""
    if not report.exists():
        return ""
    lines, keep = [], False
    for line in report.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            keep = line == "## Headline"
        elif keep and line.startswith("|"):
            lines.append(line)
    return "\n".join(lines)


def run(config: str, run_id: str, chosen: list[str], ready_file: str | None = None) -> Path:
    cfg = load_sweep(config)
    names = [e.name for e in cfg.endpoints]
    urls = {e.name: e.base_url for e in cfg.endpoints}
    unknown = sorted(set(chosen) - set(names))
    if unknown:
        raise SystemExit(f"unknown engines {unknown}; the config has {names}")
    root = cfg.path(cfg.output_dir)
    folder = {n: root / f"{run_id}-{n}" for n in names}
    for n in names:
        if chosen and n not in chosen and not (folder[n] / "DONE").exists():
            mark(folder[n], "SKIPPED", "not chosen for this run")
    if ready_file:
        Path(ready_file).touch()

    for n in names:  # the order of the init containers
        if (folder[n] / "DONE").exists():
            log(f"{n}: measured before this pod started (a retry), skipping")
            continue
        if (folder[n] / "SKIPPED").exists():
            log(f"{n}: skipped: {reason(folder[n])}")
            continue
        log(f"{n}: waiting for its server at {urls[n]}. A node's first start pulls the image and downloads the "
            f"weights; the server's own log is nautilus/logs/{run_id}-{n}.log on the volume")
        if not wait_ready(n, urls[n], folder[n]):
            log(f"{n}: skipped: {reason(folder[n])}")
            continue
        try:
            measure(config, run_id, n, folder[n])
        except subprocess.CalledProcessError as err:
            mark(folder[n], "SKIPPED", f"the measurement failed (exit status {err.returncode}); see the log above")
            log(f"{n}: {reason(folder[n])}")
            continue
        mark(folder[n], "DONE")
        log(f"{n}: done")

    measured = [n for n in names if (folder[n] / "DONE").exists()]
    if len(measured) > 1:
        out = root / run_id
        shutil.rmtree(out, ignore_errors=True)  # a retry: rebuilt from the engines' runs, which stay
        subprocess.run([*SERVEBENCH, "merge", *(str(folder[n]) for n in measured), "--out", str(out)], check=True)
    elif measured:
        out = folder[measured[0]]
    else:
        out = None
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    env = [f"run {run_id}  node {os.environ.get('NODE_NAME', 'unknown')}  {now}"]
    for n in names:
        gpu = folder[n] / "gpu.txt"
        state = "measured" if n in measured else f"skipped: {reason(folder[n])}"
        env.append(f"{n}  gpu {gpu.read_text(encoding='utf-8').strip() if gpu.exists() else 'unknown'}  {state}")
    summary = [f"Engines measured: {', '.join(measured) or 'none'}", *env[1:]]
    if out is not None:
        (out / "environment.txt").write_text("\n".join(env) + "\n", encoding="utf-8")
        summary += [f"Results: {out.relative_to(root.parent).as_posix()} (./nautilus/run.sh fetch copies them)",
                    headline(out / "report.md")]
    finished = root / f"{run_id}.finished"
    finished.write_text("\n".join(filter(None, summary)) + "\n", encoding="utf-8")
    log("finished\n" + finished.read_text(encoding="utf-8"))
    return finished


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("run_id")
    ap.add_argument("engines", nargs="*", help="only these engines (default: every endpoint of the config)")
    ap.add_argument("--ready-file")
    ap.add_argument("--once", action="store_true", help="return when done instead of idling (not as a sidecar)")
    a = ap.parse_args()
    try:
        run(a.config, a.run_id, a.engines, a.ready_file)
    except (Exception, SystemExit) as err:  # the main container must learn of it, not wait forever
        cfg = load_sweep(a.config)
        root = cfg.path(cfg.output_dir)
        for e in cfg.endpoints:  # so the engines' containers stop waiting for their turn
            folder = root / f"{a.run_id}-{e.name}"
            if not (folder / "DONE").exists() and not (folder / "SKIPPED").exists():
                mark(folder, "SKIPPED", f"the benchmark stopped: {err}")
        if a.ready_file:
            Path(a.ready_file).touch()
        (root / f"{a.run_id}.failed").write_text(f"the benchmark stopped: {err}\n", encoding="utf-8")
        log(f"error: {err}")
        if a.once:
            raise
    while not a.once:  # a sidecar that exits is restarted; the pod stops it when the main container is done
        time.sleep(3600)
    return 0


if __name__ == "__main__":
    sys.exit(main())
