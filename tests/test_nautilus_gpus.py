"""nautilus/gpus.py: the free-GPU arithmetic, on made-up nodes (no network)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("nautilus_gpus", ROOT / "nautilus" / "gpus.py")
gpus = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpus)

GIB = 2**30


def test_free_gpus_count_only_open_nodes_with_room():
    product = {"a": "L4", "b": "L4", "c": "L4", "d": "L4", "e": "A10"}
    alloc = {n: {"nvidia_com_gpu": 8, "cpu": 64, "memory": 256 * GIB} for n in product}
    used = {
        "a": {"nvidia_com_gpu": 6, "cpu": 20, "memory": 100 * GIB},  # 2 free, room
        "b": {"nvidia_com_gpu": 7, "cpu": 62, "memory": 100 * GIB},  # 1 free, but only 2 CPUs left
        "c": {"nvidia_com_gpu": 8, "cpu": 8, "memory": 8 * GIB},     # full
        # d: nothing running, but reserved for a group (closed)
        "e": {"nvidia_com_gpu": 3, "cpu": 10, "memory": 250 * GIB},  # 5 free, but only 6 GiB left
    }
    rows = gpus.availability(product, alloc, used, closed={"d"}, cpu=6, mem_gb=20)
    assert dict(rows["L4"]) == {"nodes": 4, "gpus": 32, "closed": 8, "free": 3, "usable": 2, "usable_nodes": 1}
    assert dict(rows["A10"]) == {"nodes": 1, "gpus": 8, "free": 5}


def test_defaults_fit_the_benchmark_pod():
    """--cpu and --mem-gb default to the benchmark job's pod size, as run.sh declares it (POD_CPU, POD_MEM_GB;
    tests/test_nautilus.py checks those against the template)."""
    import re

    run_sh = (ROOT / "nautilus" / "run.sh").read_text(encoding="utf-8")
    cpu, mem = (re.search(rf"^{v}=(\d+)", run_sh, re.MULTILINE)[1] for v in ("POD_CPU", "POD_MEM_GB"))
    text = (ROOT / "nautilus" / "gpus.py").read_text(encoding="utf-8")
    assert f'"--cpu", type=float, default={cpu},' in text
    assert f'"--mem-gb", type=float, default={mem},' in text


def test_big_gpus_are_counted_by_their_own_resource():
    """A100/H100/H200 nodes offer their GPUs as nvidia.com/<type>, not nvidia.com/gpu."""
    alloc = {"h": {"nvidia_com_h200": 8, "cpu": 64, "memory": 512 * GIB}}
    used = {"h": {"nvidia_com_h200": 4, "cpu": 63.9, "memory": 10 * GIB}}
    rows = gpus.availability({"h": "H200"}, alloc, used, closed=set(), cpu=6, mem_gb=20)
    assert dict(rows["H200"]) == {"nodes": 1, "gpus": 8, "free": 4}  # free, but no CPU left for the pod
    assert gpus.gpu_resource(alloc["h"]) == "nvidia_com_h200" and gpus.gpu_resource({"cpu": 4}) is None
