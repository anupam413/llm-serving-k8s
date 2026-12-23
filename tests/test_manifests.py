"""Render every kustomize overlay and variant and check the wiring that is easy to break: selectors match
pod labels, autoscalers and volumes point at objects that exist, every server is scraped and probed."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
TARGETS = [p for p in sorted((ROOT / "k8s" / "overlays").iterdir())] + \
          [p for p in sorted((ROOT / "k8s" / "variants").iterdir())]

needs_kubectl = pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl not installed")


def render(path: Path) -> list[dict]:
    out = subprocess.run(["kubectl", "kustomize", str(path)], capture_output=True, text=True, check=True).stdout
    return [d for d in yaml.safe_load_all(out) if d]


@needs_kubectl
@pytest.mark.parametrize("target", TARGETS, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_overlay_wiring(target: Path):
    docs = render(target)
    by_kind: dict[str, dict[str, dict]] = {}
    for d in docs:
        by_kind.setdefault(d["kind"], {})[d["metadata"]["name"]] = d
    deployments = by_kind.get("Deployment", {})
    assert deployments, "no deployments rendered"
    for name, dep in deployments.items():
        assert dep["metadata"].get("namespace") == "llm-serving", name
        pod = dep["spec"]["template"]
        labels = pod["metadata"]["labels"]
        assert dep["spec"]["selector"]["matchLabels"].items() <= labels.items(), name
        assert labels.get("llm-serving/metrics") == "true", f"{name} would not be scraped"
        for c in pod["spec"]["containers"]:
            assert "readinessProbe" in c and "resources" in c, f"{name}/{c['name']}"
            assert any(p.get("name") == "http" for p in c.get("ports", [])), f"{name}: PodMonitor needs port 'http'"
        for v in pod["spec"].get("volumes", []):
            if "persistentVolumeClaim" in v:
                assert v["persistentVolumeClaim"]["claimName"] in by_kind.get("PersistentVolumeClaim", {}), name
            if "configMap" in v:
                assert v["configMap"]["name"] in by_kind.get("ConfigMap", {}), name
        for c in pod["spec"]["containers"] + pod["spec"].get("initContainers", []):
            for ref in c.get("envFrom", []):
                assert ref["configMapRef"]["name"] in by_kind.get("ConfigMap", {}), name
    for name, svc in by_kind.get("Service", {}).items():
        sel = svc["spec"]["selector"]
        assert any(sel.items() <= d["spec"]["template"]["metadata"]["labels"].items() for d in deployments.values()), \
            f"service {name} selects no pods"
    for name, hpa in by_kind.get("HorizontalPodAutoscaler", {}).items():
        assert hpa["spec"]["scaleTargetRef"]["name"] in deployments, name
    for name, so in by_kind.get("ScaledObject", {}).items():
        assert so["spec"]["scaleTargetRef"]["name"] in deployments, name
        target = deployments[so["spec"]["scaleTargetRef"]["name"]]
        variant = target["spec"]["template"]["metadata"]["labels"]["variant"]
        assert f'variant="{variant}"' in so["spec"]["triggers"][0]["metadata"]["query"], name


@needs_kubectl
def test_gpu_and_cpu_variants_differ_where_they_should():
    cpu = {(d["kind"], d["metadata"]["name"]): d for d in render(ROOT / "k8s" / "variants" / "llamacpp-q4")}
    gpu = {(d["kind"], d["metadata"]["name"]): d for d in render(ROOT / "k8s" / "variants" / "llamacpp-q4-cuda")}
    c = cpu["Deployment", "llamacpp-q4"]["spec"]["template"]["spec"]["containers"][0]
    g = gpu["Deployment", "llamacpp-q4-cuda"]["spec"]["template"]["spec"]["containers"][0]
    assert "--n-gpu-layers" not in c["args"] and "--n-gpu-layers" in g["args"]
    assert g["image"].endswith(":server-cuda") and "nvidia.com/gpu" in g["resources"]["limits"]


def test_dashboard_is_valid_and_up_to_date():
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_dashboard

    path = ROOT / "k8s" / "monitoring" / "dashboards" / "llm-serving.json"
    committed = json.loads(path.read_text(encoding="utf-8"))
    assert committed == make_dashboard.build(), "run: python scripts/make_dashboard.py"
    ids = [p["id"] for p in committed["panels"]]
    assert len(ids) == len(set(ids))
    for p in committed["panels"]:
        if p["type"] != "row":
            assert p["targets"] and all(t["expr"] for t in p["targets"])


def test_ara_configmap_matches_ara_repo():
    ours = ROOT / "k8s" / "assistant" / "ara-k8s.yaml"
    theirs = ROOT.parent / "agentic-research-assistant" / "configs" / "k8s.yaml"
    if not theirs.exists():
        pytest.skip("agentic-research-assistant repo not checked out next to this one")
    assert yaml.safe_load(ours.read_text(encoding="utf-8")) == yaml.safe_load(theirs.read_text(encoding="utf-8"))
