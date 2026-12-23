"""Record how the autoscalers react during a load test: poll `kubectl get deploy` and write a CSV timeline
(t, deployment, replicas, ready). Run it in a second terminal while a sweep is running, then put the CSV in
the run directory as scaling.csv so the report draws the replica chart."""

from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path


def poll(namespace: str, selector: str | None = None) -> list[dict[str, object]]:
    cmd = ["kubectl", "get", "deploy", "-n", namespace, "-o", "json"]
    if selector:
        cmd += ["-l", selector]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30).stdout
    now = time.time()
    return [{"t": round(now, 2), "deployment": d["metadata"]["name"],
             "replicas": int(d.get("status", {}).get("replicas") or 0),
             "ready": int(d.get("status", {}).get("readyReplicas") or 0)}
            for d in json.loads(out).get("items", [])]


def watch(out: Path, namespace: str = "llm-serving", interval_s: float = 5.0, duration_s: float = 900.0,
          selector: str | None = None) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    end, rows = time.time() + duration_s, 0
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["t", "deployment", "replicas", "ready"])
        writer.writeheader()
        while time.time() < end:
            for row in poll(namespace, selector):
                writer.writerow(row)
                rows += 1
            f.flush()
            time.sleep(interval_s)
    return rows
