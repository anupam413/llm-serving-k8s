# LLM Serving on Kubernetes: Throughput & Quantization Benchmark

Serve the same open model (Qwen2.5-1.5B-Instruct) several ways on Kubernetes and measure what each choice costs:

- **Engines:** vLLM vs. llama.cpp.
- **Precision:** INT4 (Q4_K_M GGUF, AWQ) vs. FP16.
- **Autoscaling:** CPU-based HPA vs. queue-depth KEDA.
- **Load tests:** closed loop and open loop, with TTFT, TPOT, goodput under an SLO, and **cost per 1M output tokens**.
- **Observability:** Prometheus scraping and a Grafana dashboard.

The cluster also runs the [Agentic Research Assistant](../agentic-research-assistant) on the INT4 server, which makes it the deployment that [RedLoop](../redloop) red-teams.

```mermaid
flowchart LR
  subgraph kind["Kubernetes (kind on a laptop, or a GPU cluster)"]
    subgraph ns["namespace llm-serving"]
      q4["llama.cpp Q4_K_M<br/>HPA on CPU"]
      f16["llama.cpp F16<br/>HPA on CPU"]
      vf["vLLM FP16<br/>KEDA on queue depth"]
      va["vLLM AWQ-INT4<br/>KEDA on queue depth"]
      ara["ARA assistant"] --> q4
    end
    subgraph mon["namespace monitoring"]
      prom["Prometheus"] --> graf["Grafana dashboard"]
    end
    prom -. PodMonitor scrapes /metrics .-> ns
  end
  sb["servebench<br/>(load generator)"] -- "OpenAI API, streaming" --> q4 & f16 & vf & va
  sb -- "query_range per load level" --> prom
  sb --> rep["report.md + charts<br/>cost per 1M tokens"]
```

## What gets measured

| Metric | Definition |
|---|---|
| TTFT | time from sending a request to the first streamed token (prefill plus queueing) |
| TPOT | (end-to-end − TTFT) / (output tokens − 1): decode speed as one user sees it |
| Output tok/s | output tokens of all successful requests / wall time of the load level |
| Goodput | requests per second that individually meet both the TTFT and the TPOT target |
| Meets SLO | p95 TTFT and p95 TPOT under target, with no errors |
| Cost per 1M output tokens | hourly price / (tok/s × 3600) × 10⁶, at the **highest-throughput level that still meets the SLO** |

Every endpoint receives the same prompts in the same order (fixed seed). Generation length is fixed with `ignore_eos`, so engines are compared on equal work. During each load level, Prometheus records replicas, CPU, memory and queue depth.

A separate **quality check** (`servebench quality`) sends INT4 and FP16 servers the same questions with known answers. It reports accuracy, plus agreement between the two, so the speed gain can be weighed against any quality loss. `scripts/quantize_gguf.sh` also measures the perplexity gap.

## Results

First run, on Nautilus on 2026-12-22: Qwen2.5-1.5B-Instruct on one NVIDIA A10 (23 GB), with all three engines run one after another in one Job on the same card. The load was closed-loop, with 1 to 64 concurrent users and 512 input and 256 output tokens per request. The SLO was p95 time to first token (TTFT) ≤ 1 s and p95 time per output token (TPOT) ≤ 50 ms. The Job took 27 minutes. Full report: [docs/results/servebench-20261221-194018/report.md](docs/results/servebench-20261221-194018/report.md).

| Engine | Weights | Best output tok/s within the SLO | Users | p95 TTFT / TPOT there | Quality check (60 questions) |
|---|---|---:|---:|---|---:|
| vLLM | FP16 | 4,898 | 64 | 352 ms / 12 ms | 86.7% |
| vLLM | AWQ INT4 | **6,359** | 64 | 306 ms / 9 ms | 73.3% |
| llama.cpp (CUDA) | Q4_K_M | 1,249 | 16 | 212 ms / 12 ms | 83.3% |

![Throughput vs latency](docs/results/servebench-20261221-194018/throughput_vs_latency.png)

- **AWQ was faster but lost quality.** It was 30% faster than FP16 at 64 users and twice as fast for a single user (243 vs 121 tok/s). But it got 8 more of the 60 check questions wrong: 73.3% against 86.7%.
- **llama.cpp's Q4_K_M lost less quality.** It scored 83.3% and gave the same answer as FP16 on 92% of questions.
- **vLLM's throughput figures are lower bounds.** Both vLLM endpoints met the SLO at every level up to 64 users, the top of the sweep.
- **llama.cpp's ceiling comes from our configuration.** It ran with `--parallel 16`, so beyond 16 users requests wait for a free slot: TTFT rose to 3.6 s at 32 users and the SLO failed.
- **No cost per token is quoted,** because Nautilus is free for research. Set a cloud price for the same GPU to get one.
- **Each level ran once,** with no repeats.

The fake-server dry run (`configs/sweep-fake.yaml`) produces numbers from a latency model, not from a model. The report and every chart label it **SIMULATION**.

## Quick start

### 0. Dry run: no model, no cluster (1 minute)

```bash
python -m venv .venv && . .venv/Scripts/activate     # Windows Git Bash; use .venv/bin/activate on Linux/macOS
pip install -e ".[dev]"
pytest -q                                               # 30 tests, includes manifest wiring checks
servebench sweep -c configs/sweep-fake.yaml             # results/<run>/report.md (marked SIMULATION)
```

### 1. Laptop: kind cluster on CPU, llama.cpp Q4 vs F16

Needs Docker Desktop, `kind`, `helm` and `kubectl`. On Windows: `winget install Kubernetes.kind Helm.Helm`, then run the scripts in Git Bash. Plan for about 6 GB of RAM for the cluster, and about 5 GB of disk for images and models.

```bash
./scripts/cluster_up.sh                    # kind + kube-prometheus-stack + metrics-server
./scripts/deploy.sh laptop                 # downloads the two GGUF files on first start
./scripts/port_forward.sh &                # Prometheus :9090, Grafana :3000 (prints the admin password)
servebench sweep -c configs/sweep-laptop.yaml
servebench quality -c configs/sweep-laptop.yaml   # INT4 vs F16 accuracy, added to the same report
```

The model servers are reached through NodePorts mapped to localhost: Q4 on `:30081` and F16 on `:30082`. A `kubectl port-forward` would send every request to one pod, so autoscaled replicas would never receive traffic.

To watch autoscaling, run `servebench watch-scaling -o results/<run>/scaling.csv` in a second terminal during a sweep, then `servebench report results/<run>` to add the replica chart.

### 2. The assistant on the cluster

```bash
./scripts/build_ara_image.sh               # docker build ../agentic-research-assistant, kind load
./scripts/deploy.sh laptop-assistant       # llama.cpp Q4 + ARA + monitoring; ARA on localhost:30080
curl -s localhost:30080/v1/ask -H 'content-type: application/json' -d '{"question":"What is RRF?"}'
```

Point RedLoop's `configs/ara.yaml` at `http://localhost:30080` to red-team this deployment. Note that red-teaming needs `allow_fixtures: true`, which the in-cluster config leaves off on purpose.

### 3. GPU: vLLM FP16 vs vLLM AWQ vs llama.cpp CUDA

Any cluster with NVIDIA GPUs and the NVIDIA device plugin works (GKE, EKS, or k3s on a GPU box). Each server takes a whole GPU, so on a single GPU, deploy and measure one variant at a time:

```bash
WITH_KEDA=1 ./scripts/install_addons.sh
# set the GPU's hourly price in configs/pricing.yaml
for v in vllm-fp16 vllm-awq llamacpp-q4-cuda; do
  ./scripts/deploy.sh variant $v
  # port-forward the variant (see configs/sweep-gpu.yaml), then:
  servebench sweep -c configs/sweep-gpu.yaml -e $v --run-id gpu-$v
  servebench quality -c configs/sweep-gpu.yaml -e $v --run-dir results/gpu-$v
  kubectl delete -k k8s/variants/$v
done
servebench merge results/gpu-vllm-fp16 results/gpu-vllm-awq results/gpu-llamacpp-q4-cuda --out results/gpu
```

On a cluster with 3 or more GPUs, `./scripts/deploy.sh gpu` deploys all three at once.

### 4. Nautilus: the GPU comparison on a shared research cluster

[Nautilus](https://nrp.ai), run by the National Research Platform, is a Kubernetes cluster with GPUs that is free for research. The comparison runs there as one Job, like the other projects' Nautilus runs. It waits in the cluster's queue by itself, so your laptop can be off, and it releases the GPU as soon as it ends.

```bash
export NRP_NAMESPACE=<your namespace>
./nautilus/run.sh gpus                          # free GPUs this job could get right now (Nautilus is often full)
./nautilus/run.sh submit                        # vllm-fp16, vllm-awq, llamacpp-q4-cuda; or name some of them
./nautilus/run.sh logs                          # Ctrl-C stops following, not the job
./nautilus/run.sh fetch                         # results into results/, logs into nautilus/logs/
```

One pod with one GPU runs the three engines one after another ([nautilus/bench-job.yaml](nautilus/bench-job.yaml)):

- The engines are init containers, which Kubernetes runs one at a time, in order, so each has the GPU to itself while it is measured. Their settings are those of the kind setup (a test checks this), and vLLM is pinned to the image of the first A10 run.
- The load generator, [nautilus/engines.py](nautilus/engines.py), runs next to them as a native sidecar. It waits until an engine's server answers on localhost, runs the sweep and the quality check against it, and marks the engine done on the shared volume. The engine's container then stops its server, and the next engine starts. Measuring from inside the pod also keeps requests off the wide-area links between Nautilus sites.
- At the end it merges the runs into `results/<run>/`, with one report and an `environment.txt` that records the node and the GPU. `fetch` also writes each pod's image digests to `nautilus/logs/`.
- An engine that is not ready within 90 minutes, whose server exits, or whose sweep fails is marked SKIPPED with the reason, and the other engines still run. If the pod itself fails, the Job retries once and skips the engines already measured.

Any GPU will do, as long as it runs all three engines. The job asks for compute capability 8.0 or newer (Ampere, Ada, Hopper), as tested, and 15 to 50 GB. That is about 14 models on Nautilus, matched against the labels NVIDIA's feature discovery puts on every GPU node. The upper limit leaves the 80 GB A100s and H100s to those who need them. All three engines run on the same card, so the comparison is fair. To choose the models yourself, set `NRP_GPU`, for example `NVIDIA-L4`, or a comma-separated list. Weights are downloaded once into the shared volume's cache. Settings shared by all four projects (namespace, volume, storage class) are in [nautilus/nrp.sh](nautilus/nrp.sh).

Read the cluster's usage policy at docs.nrp.ai before running. It does not allow Deployments to request GPUs, which is why this is a Job. This run does not include autoscaling, because without KEDA in your namespace there is no queue-depth trigger to scale on. Autoscaling is shown on the kind cluster instead.

## Design choices

- **kustomize over Helm for the app.** One base per engine; a variant changes only the model file, the resources and a label (`nameSuffix`, `labels`, `configMapGenerator` merge). `tests/test_manifests.py` renders every overlay and checks the wiring that typos break: selectors match pod labels, and autoscalers, PVCs and ConfigMaps point at objects that exist.
- **Two autoscaling signals, on purpose.** llama.cpp uses CPU utilization, which is easy but misleading: decode keeps every thread busy even for a single request. vLLM uses KEDA on `vllm:num_requests_waiting`, which tracks overload directly. The replica timeline shows the difference.
- **Models live on PVCs and are fetched by an init container.** That keeps images small and generic; the trade-off is a slow first start.
- **The ARA pod is hardened:** non-root, read-only root filesystem, no privilege escalation. Red-teaming fixtures are disabled.

## Limits

- On a 4-core laptop, CPU decoding of a 1.5B model reaches tens of tokens per second, not thousands. The laptop setup demonstrates the method; the GPU path gives the headline numbers.
- `kube-prometheus-stack` is configured for a local cluster: alertmanager is off and `--kubelet-insecure-tls` is set for metrics-server. Do not reuse that setup in production.
- Each load level runs once. Repeat a sweep before reading small differences.
- On a drive formatted as exFAT or FAT32, git cannot store the executable bit. After `git init`, run `git update-index --chmod=+x scripts/*.sh`.

See [description.md](description.md) for what every file does.
