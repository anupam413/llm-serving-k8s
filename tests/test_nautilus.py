"""The Nautilus job (nautilus/): the template renders to a pod that fits a shared namespace and runs the engines of
the sweep config, in order, with the settings of the kind setup. Its two moving parts work: the engine wrapper stops
its server once the engine is measured, and engines.py measures each engine in turn (here against fake servers)."""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
NAUTILUS = ROOT / "nautilus"
RUN_ID = "servebench-20261221-120000"
# Git Bash or a Linux bash from PATH (on Windows a bare "bash" can start WSL's, from System32, instead)
BASH = next((b for b in [shutil.which("bash")] if b and "system32" not in b.lower()), None)
needs_bash = pytest.mark.skipif(BASH is None, reason="bash not installed")

TEMPLATE = yaml.safe_load((NAUTILUS / "bench-job.yaml").read_text(encoding="utf-8"))
POD = TEMPLATE["spec"]["template"]["spec"]
SWEEP = yaml.safe_load((ROOT / "configs" / "sweep-nautilus.yaml").read_text(encoding="utf-8"))


def run_sh(name: str) -> str:
    m = re.search(rf"^{name}=(.+?)\s*(#.*)?$", (NAUTILUS / "run.sh").read_text(encoding="utf-8"), re.MULTILINE)
    assert m, name
    return m.group(1)


def quantity(v: str) -> float:
    """CPU in cores, memory in GiB."""
    for suffix, f in (("Gi", 1.0), ("Mi", 1 / 1024), ("m", 1 / 1000)):
        if str(v).endswith(suffix):
            return float(str(v)[: -len(suffix)]) * f
    return float(v)


def pod_request(pod: dict, res: str) -> float:
    """What the scheduler reserves for the pod: the peak over the init containers (each with the native sidecars
    started before it), or the app containers together with every sidecar, whichever is larger."""
    sidecars = peak = 0.0
    for c in pod["initContainers"]:
        r = quantity(c["resources"]["requests"].get(res, "0"))
        if c.get("restartPolicy") == "Always":
            sidecars += r
            peak = max(peak, sidecars)
        else:
            peak = max(peak, sidecars + r)
    apps = sum(quantity(c["resources"]["requests"].get(res, "0")) for c in pod["containers"])
    return max(peak, apps + sidecars)


def engines() -> list[dict]:
    return [c for c in POD["initContainers"] if "nvidia.com/gpu" in c["resources"]["requests"]]


def arg(c: dict, flag: str) -> str:
    return c["args"][c["args"].index(flag) + 1]


def literals(path: str) -> dict[str, str]:
    """The configMapGenerator literals of a kustomization, as a dict."""
    k = yaml.safe_load((ROOT / path / "kustomization.yaml").read_text(encoding="utf-8"))
    return dict(lit.split("=", 1) for gen in k["configMapGenerator"] for lit in gen["literals"])


@needs_bash
def test_job_fits_a_shared_namespace():
    """The real nrp_render: one GPU, requests equal to limits, a pod size that matches run.sh, the job's GPU needs."""
    settings = "".join(f"{v}={run_sh(v)}\n" for v in ("TEMPLATE", "GPU_MIN_COMPUTE", "GPU_MIN_GB"))
    script = f"{settings}NRP_GPU=\nsource nautilus/nrp.sh\nRUN_ID={RUN_ID} NS=my-lab\nnrp_render\n"
    # on stdin: Windows hands a command line to Git Bash with its backslashes parsed as escapes
    run = subprocess.run([BASH, "-s"], input=script, cwd=ROOT, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    code = [ln for ln in run.stdout.splitlines() if not ln.lstrip().startswith("#")]
    assert not [ln for ln in code if re.search(r"__[A-Z_]+__", ln)], "placeholder left unfilled"
    job = yaml.safe_load(run.stdout)
    pod = job["spec"]["template"]["spec"]
    assert (job["kind"], job["metadata"]["name"], job["metadata"]["namespace"]) == ("Job", RUN_ID, "my-lab")
    assert job["metadata"]["labels"]["app.kubernetes.io/name"] == run_sh("APP")
    assert job["spec"]["backoffLimit"] >= 1  # the retry skips measured engines
    assert "activeDeadlineSeconds" not in job["spec"] and pod["activeDeadlineSeconds"] > 0  # queueing is free
    assert pod["restartPolicy"] == "Never"
    for c in pod["initContainers"] + pod["containers"]:
        res = c["resources"]
        assert res["requests"] == res["limits"] and {"cpu", "memory"} <= res["requests"].keys(), c["name"]
    assert all(c["resources"]["requests"]["nvidia.com/gpu"] == "1" for c in engines())
    assert pod_request(pod, "nvidia.com/gpu") == 1
    assert pod_request(pod, "cpu") == float(run_sh("POD_CPU"))
    assert pod_request(pod, "memory") == float(run_sh("POD_MEM_GB"))
    sidecar = pod["initContainers"][0]
    assert sidecar["name"] == run_sh("MAIN") and sidecar["restartPolicy"] == "Always" and "startupProbe" in sidecar
    term = pod["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]["nodeSelectorTerms"][0]
    assert term["matchExpressions"] == [
        {"key": "nvidia.com/gpu.compute.major", "operator": "Gt", "values": [str(int(run_sh("GPU_MIN_COMPUTE")) - 1)]},
        {"key": "nvidia.com/gpu.memory", "operator": "Gt", "values": [str(int(run_sh("GPU_MIN_GB")) * 1000)]},
        {"key": "nvidia.com/gpu.memory", "operator": "Lt", "values": ["50000"]}]
    volumes = {v["name"]: v for v in pod["volumes"]}
    assert volumes["code"]["configMap"]["name"] == RUN_ID
    assert volumes["data"]["persistentVolumeClaim"]["claimName"] == "cv-projects"


def test_engines_follow_the_sweep_config_and_the_kind_setup():
    """Same engines in the same order everywhere, each on its endpoint's port, with the kind manifests' settings."""
    names = [e["name"] for e in SWEEP["endpoints"]]
    assert [c["name"] for c in engines()] == names == run_sh("ENGINES").strip("()").split()
    for c, ep in zip(engines(), SWEEP["endpoints"], strict=True):
        assert ep["base_url"] == f"http://127.0.0.1:{arg(c, '--port')}/v1" and arg(c, "--host") == "127.0.0.1"
        assert c["command"][2] == engines()[0]["command"][2], "every engine runs under the same wrapper"
    assert len({arg(c, "--port") for c in engines()}) == len(names)  # a stopping server never answers for the next

    fp16, awq, llama = engines()
    base = literals("k8s/vllm")
    for c, model_id in ((fp16, base["MODEL_ID"]), (awq, literals("k8s/variants/vllm-awq")["MODEL_ID"])):
        assert arg(c, "--model") == model_id
        assert arg(c, "--served-model-name") == base["MODEL_ALIAS"]
        assert arg(c, "--dtype") == base["DTYPE"]
        assert arg(c, "--max-model-len") == base["MAX_MODEL_LEN"]
        assert arg(c, "--gpu-memory-utilization") == base["GPU_MEMORY_UTILIZATION"]
    assert fp16["image"] == awq["image"]
    lc = literals("k8s/llamacpp") | literals("k8s/variants/llamacpp-q4-cuda")
    assert arg(llama, "-m") == f"/data/cache/gguf/{lc['MODEL_FILE']}" and arg(llama, "--alias") == lc["MODEL_ALIAS"]
    assert (arg(llama, "-c"), arg(llama, "--parallel"), arg(llama, "--threads")) == (
        lc["CTX_SIZE"], lc["PARALLEL"], lc["THREADS"])
    assert arg(llama, "--n-gpu-layers") == "99"
    fetcher = next(c for c in POD["initContainers"] if c["name"] == "fetch-gguf")
    fetch = {e["name"]: e.get("value") for e in fetcher["env"]}
    assert fetch["URL"] == lc["MODEL_URL"] and fetch["FILE"] == arg(llama, "-m")
    assert {ep["model"] for ep in SWEEP["endpoints"]} == {base["MODEL_ALIAS"]}


@needs_bash
def test_engine_wrapper_stops_its_server_once_measured(tmp_path: Path):
    wrapper = engines()[0]["command"][2]
    env = {**os.environ, "STATE": tmp_path.as_posix(), "RUN_ID": "r", "ENGINE": "e", "POLL_S": "1"}
    out = tmp_path / "results" / "r-e"

    def wrap(server: list[str], timeout: float = 60, after=None) -> subprocess.CompletedProcess:
        if after:
            threading.Timer(2, after).start()
        # on stdin, like the other bash tests ("$@" is the server)
        return subprocess.run([BASH, "-s", "--", *server], input=wrapper, env=env, capture_output=True, text=True,
                              timeout=timeout, check=False)

    out.mkdir(parents=True)
    (out / "DONE").write_text("")
    started = tmp_path / "started"
    run = wrap(["touch", started.as_posix()])  # measured before (a retry): the server is not started
    assert run.returncode == 0 and "DONE already" in run.stdout and not started.exists()

    (out / "DONE").unlink()
    t = time.monotonic()
    run = wrap(["sleep", "60"], after=lambda: (out / "DONE").write_text(""))  # measured while it runs: stopped
    assert run.returncode == 0 and "stopping the server" in run.stdout, run.stderr
    assert time.monotonic() - t < 20

    (out / "DONE").unlink()
    run = wrap([BASH, "-c", "echo loading; exit 3"])  # the server dies: SKIPPED with the reason, the run goes on
    assert run.returncode == 0
    assert "exited with status 3" in (out / "SKIPPED").read_text()
    assert "loading" in (tmp_path / "nautilus" / "logs" / "r-e.log").read_text()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_engines_py_measures_each_engine_in_turn(tmp_path: Path):
    pytest.importorskip("httpx")  # servebench's own dependencies
    cli = [sys.executable, "-c", "from servebench.cli import app; app()"]
    ports = {n: free_port() for n in "abc"}  # c never starts
    servers = [subprocess.Popen([*cli, "fake-server", "--port", str(ports[n]), "--ttft-ms", "5",
                                 "--decode-tps", "400"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
               for n in "ab"]
    cfg = tmp_path / "configs" / "sweep.yaml"
    cfg.parent.mkdir()
    cfg.write_text(yaml.safe_dump({
        "project_root": tmp_path.as_posix(), "output_dir": "results", "mode": "closed", "concurrency": [1],
        "workload": {"input_tokens": 16, "output_tokens": 8, "requests_per_level": 3, "warmup_requests": 0},
        "endpoints": [{"name": n, "engine": "other", "quant": "fp16", "model": "m", "hardware": "laptop",
                       "base_url": f"http://127.0.0.1:{p}/v1"} for n, p in ports.items()]}))
    env = {**os.environ, "ENGINE_START_TIMEOUT_S": "20", "QUALITY_N": "2"}
    results = tmp_path / "results"

    def engines_py(*args: str) -> subprocess.CompletedProcess:
        run = subprocess.run([sys.executable, str(NAUTILUS / "engines.py"), str(cfg), *args, "--once"], env=env,
                             capture_output=True, text=True, timeout=600, check=False)
        assert run.returncode == 0, run.stdout + run.stderr
        return run

    try:
        engines_py("r1")
        assert (results / "r1-a" / "DONE").exists() and (results / "r1-b" / "DONE").exists()
        assert "did not answer" in (results / "r1-c" / "SKIPPED").read_text()
        assert (results / "r1" / "report.md").exists()  # a and b merged into one report
        finished = (results / "r1.finished").read_text()
        assert "Engines measured: a, b" in finished and "Results: results/r1 " in finished
        assert "| a |" in finished  # the headline table
        assert "c  gpu unknown  skipped: the server did not answer" in (results / "r1" / "environment.txt").read_text()

        t = time.monotonic()
        rerun = engines_py("r1")  # a retry of the pod: nothing is measured twice
        assert "measured before this pod started" in rerun.stdout and time.monotonic() - t < 60

        ready = tmp_path / "ready"
        engines_py("r2", "b", "--ready-file", str(ready))  # only b
        assert ready.exists() and (results / "r2-b" / "DONE").exists()
        assert all((results / f"r2-{n}" / "SKIPPED").read_text().strip() == "not chosen for this run" for n in "ac")
        assert "Results: results/r2-b " in (results / "r2.finished").read_text()
    finally:
        for s in servers:
            s.terminate()
            s.wait(timeout=30)
