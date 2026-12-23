"""Query Prometheus (port-forwarded from the cluster) for what the cluster did during a load level:
replicas, CPU per pod, queue depth. Attached to each level of a sweep when `prometheus_url` is set."""

from __future__ import annotations

from typing import Any

import httpx

DEFAULT_QUERIES = {
    "replicas": 'sum by (deployment) (kube_deployment_status_replicas{namespace="llm-serving"})',
    "cpu_cores": 'sum by (pod) (rate(container_cpu_usage_seconds_total{namespace="llm-serving", container!=""}[1m]))',
    "memory_gib": 'sum by (pod) (container_memory_working_set_bytes{namespace="llm-serving", container!=""}) / 2^30',
    "queue_llamacpp": "sum by (variant) (llamacpp:requests_deferred)",
    "queue_vllm": "sum by (variant) (vllm:num_requests_waiting)",
}


class Prometheus:
    def __init__(self, base_url: str, timeout_s: float = 10.0):
        self.client = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s)

    def query_range(self, expr: str, start: float, end: float, step: str = "5s") -> list[dict[str, Any]]:
        r = self.client.get("/api/v1/query_range", params={"query": expr, "start": start, "end": end, "step": step})
        r.raise_for_status()
        return r.json().get("data", {}).get("result", [])


def snapshot(base_url: str, start: float, end: float,
             queries: dict[str, str] | None = None) -> dict[str, dict[str, dict[str, float]]]:
    """For each query and series: mean and max over [start, end]. Missing metrics are skipped quietly."""
    prom = Prometheus(base_url)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, expr in (queries or DEFAULT_QUERIES).items():
        try:
            series = prom.query_range(expr, start, end)
        except httpx.HTTPError:
            continue
        for s in series:
            vals = [float(v) for _, v in s.get("values", []) if v not in ("NaN", "+Inf", "-Inf")]
            if vals:
                label = ",".join(f"{k}={v}" for k, v in sorted(s.get("metric", {}).items())) or "total"
                out.setdefault(name, {})[label] = {"mean": round(sum(vals) / len(vals), 3), "max": round(max(vals), 3)}
    return out
