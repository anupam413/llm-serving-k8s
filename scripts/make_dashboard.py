"""Generate the Grafana dashboard (k8s/monitoring/dashboards/llm-serving.json) from a compact panel list.

    python scripts/make_dashboard.py

Each panel queries both engines (llama.cpp and vLLM metric names) so one dashboard serves every overlay.
Series are split by the `variant` label that the PodMonitor copies from the pod labels.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "k8s" / "monitoring" / "dashboards" / "llm-serving.json"
NS = 'namespace="llm-serving"'

ROWS: list[tuple[str, list[tuple[str, str, list[tuple[str, str]]]]]] = [
    ("Inference servers", [
        ("Output tokens / s", "short", [
            ("sum by (variant) (rate(llamacpp:tokens_predicted_total[1m]))", "{{variant}}"),
            ("sum by (variant) (rate(vllm:generation_tokens_total[1m]))", "{{variant}}"),
        ]),
        ("Queue depth (requests waiting)", "short", [
            ("sum by (variant) (llamacpp:requests_deferred)", "{{variant}}"),
            ("sum by (variant) (vllm:num_requests_waiting)", "{{variant}}"),
        ]),
        ("Requests in flight", "short", [
            ("sum by (variant) (llamacpp:requests_processing)", "{{variant}}"),
            ("sum by (variant) (vllm:num_requests_running)", "{{variant}}"),
        ]),
        ("vLLM time to first token", "s", [
            ("histogram_quantile(0.5, sum by (le, variant) (rate(vllm:time_to_first_token_seconds_bucket[1m])))",
             "{{variant}} p50"),
            ("histogram_quantile(0.95, sum by (le, variant) (rate(vllm:time_to_first_token_seconds_bucket[1m])))",
             "{{variant}} p95"),
        ]),
        ("KV cache usage", "percentunit", [
            ("max by (variant) (llamacpp:kv_cache_usage_ratio)", "{{variant}}"),
            ("max by (variant) (vllm:gpu_cache_usage_perc or vllm:kv_cache_usage_perc)", "{{variant}}"),
        ]),
        ("Prompt tokens / s", "short", [
            ("sum by (variant) (rate(llamacpp:prompt_tokens_total[1m]))", "{{variant}}"),
            ("sum by (variant) (rate(vllm:prompt_tokens_total[1m]))", "{{variant}}"),
        ]),
    ]),
    ("Cluster", [
        ("Replicas by deployment", "short", [
            (f"sum by (deployment) (kube_deployment_status_replicas{{{NS}}})", "{{deployment}}"),
        ]),
        ("CPU cores by pod", "short", [
            (f'sum by (pod) (rate(container_cpu_usage_seconds_total{{{NS}, container!=""}}[1m]))', "{{pod}}"),
        ]),
        ("Memory by pod", "bytes", [
            (f'sum by (pod) (container_memory_working_set_bytes{{{NS}, container!=""}})', "{{pod}}"),
        ]),
    ]),
    ("Agentic Research Assistant", [
        ("Requests / s", "reqps", [
            ("sum by (endpoint, status) (rate(ara_requests_total[1m]))", "{{endpoint}} {{status}}"),
        ]),
        ("Request latency p95", "s", [
            ("histogram_quantile(0.95, sum by (le, endpoint) (rate(ara_request_latency_seconds_bucket[5m])))",
             "{{endpoint}}"),
        ]),
        ("Time to first answer token p95", "s", [
            ("histogram_quantile(0.95, sum by (le) (rate(ara_time_to_first_token_seconds_bucket[5m])))", "p95"),
        ]),
        ("Guardrail events / min", "short", [
            ("sum by (guardrail, action) (rate(ara_guardrail_events_total[5m])) * 60", "{{guardrail}} {{action}}"),
        ]),
        ("Tool calls / min", "short", [
            ("sum by (tool, allowed) (rate(ara_tool_calls_total[5m])) * 60", "{{tool}} allowed={{allowed}}"),
        ]),
        ("Estimated LLM cost (USD / hour)", "currencyUSD", [
            ("sum(rate(ara_cost_usd_total[5m])) * 3600", "USD/h"),
        ]),
    ]),
]


def panel(pid: int, title: str, unit: str, targets: list[tuple[str, str]], x: int, y: int) -> dict:
    return {
        "id": pid, "type": "timeseries", "title": title,
        "datasource": {"type": "prometheus", "uid": "${datasource}"},
        "gridPos": {"h": 8, "w": 8, "x": x, "y": y},
        "fieldConfig": {"defaults": {"unit": unit, "min": 0, "custom": {"lineWidth": 2, "fillOpacity": 0,
                                                                         "showPoints": "never"}},
                        "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                    "tooltip": {"mode": "multi", "sort": "desc"}},
        "targets": [{"refId": chr(65 + i), "expr": expr, "legendFormat": legend,
                     "datasource": {"type": "prometheus", "uid": "${datasource}"}}
                    for i, (expr, legend) in enumerate(targets)],
    }


def build() -> dict:
    panels, pid, y = [], 1, 0
    for row_title, row_panels in ROWS:
        panels.append({"id": pid, "type": "row", "title": row_title, "collapsed": False,
                       "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}, "panels": []})
        pid, y = pid + 1, y + 1
        for i, (title, unit, targets) in enumerate(row_panels):
            panels.append(panel(pid, title, unit, targets, (i % 3) * 8, y + (i // 3) * 8))
            pid += 1
        y += ((len(row_panels) + 2) // 3) * 8
    return {
        "uid": "llm-serving", "title": "LLM serving", "tags": ["llm", "serving"], "timezone": "browser",
        "schemaVersion": 39, "version": 1, "refresh": "10s", "time": {"from": "now-30m", "to": "now"},
        "templating": {"list": [{"name": "datasource", "type": "datasource", "query": "prometheus",
                                 "label": "Data source", "current": {}, "hide": 0}]},
        "annotations": {"list": []}, "editable": True, "panels": panels,
    }


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(build(), indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
