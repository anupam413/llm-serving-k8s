# llm-serving-k8s: what every file does

## Top level

| File | Purpose |
|---|---|
| `.gitattributes` | Keeps shell scripts (`*.sh`, `*.sbatch`) at LF line endings, even when checked out on Windows, so they run on Linux nodes. |
| `README.md` | What the project measures, how to run it (dry run, laptop, assistant, GPU, Nautilus), design choices and limits. |
| `description.md` | This file. |
| `pyproject.toml` | Package `servebench` (the load-testing and reporting tool), its dependencies and the `servebench` command; ruff and pytest settings. |
| `.gitignore` | Ignores virtualenvs, caches, `results/` and downloaded `models/`. |
| `docs/results/servebench-20261221-194018/` | The first GPU comparison (Nautilus, one A10, 2026-12-22): report, summary, quality check, environment record and charts, copied from the git-ignored `results/` so the README can link them. |
| `.github/workflows/ci.yml` | CI. Job 1: ruff and pytest (the manifest tests run on the runner's kubectl). Job 2: renders every overlay and variant with `kubectl kustomize` and validates it with kubeconform, including the CRDs (PodMonitor, PrometheusRule, ScaledObject). |

## `servebench/`: load generator, metrics, cost, report

| File | Purpose |
|---|---|
| `__init__.py` | Package version. |
| `config.py` | Pydantic models for a sweep config: endpoints (engine, quantization, URL, hardware key, optional fake server), workload (input/output tokens, requests per level, warm-up, seed, `ignore_eos`), load mode (closed with concurrency levels, or open with request rates), SLO, pricing file and Prometheus URL. Also `load_sweep` and `load_pricing`. |
| `workload.py` | Builds the prompts: synthetic text of a controlled length, or a JSONL file. Seeded, so every engine sees identical requests. |
| `loadgen.py` | Async httpx client for OpenAI-compatible streaming. Per request it records TTFT, every inter-token gap, end-to-end time and token counts (from the server's usage block). Closed loop runs N workers; open loop uses Poisson arrivals. |
| `metrics.py` | Turns request records into a level summary: throughput (requests/s, output tok/s, total tok/s), percentiles of TTFT, TPOT, ITL and end-to-end latency, error rate, goodput, SLO attainment and `meets_slo`. |
| `cost.py` | Cost per 1M output tokens from tok/s and an hourly price (with optional utilization). Picks the best level within the SLO and the peak level. |
| `fake_server.py` | In-process OpenAI-compatible streaming server with a latency model of a batching engine: TTFT, prefill speed, decode speed, batch slowdown and maximum batch size. Tokens are scheduled on absolute deadlines, so coarse OS timers do not distort rates. Used by tests and dry runs; its output is labeled SIMULATION. |
| `prom.py` | Prometheus `query_range` client. Snapshots replicas, CPU, memory and queue depth (mean and max) for the time window of each load level. |
| `quality.py` | INT4 vs FP16 smoke test: generated questions with known integer answers (addition, multiplication, comparison, sequences, unit conversion), greedy decoding, accuracy per kind, and pairwise agreement between endpoints. Stores every endpoint's answers, so checks run at different times can be merged and agreement recomputed. |
| `sweep.py` | Runs every endpoint at every load level (starting fake servers when configured), writes per-request JSONL and `summary.json`, attaches Prometheus snapshots and cost, then writes the report. |
| `charts.py` | Static PNG charts in a fixed, validated palette with direct labels: throughput vs p95 TTFT with the SLO line, TTFT/TPOT vs load as small multiples, cost per 1M tokens, and a replica timeline. Simulation runs are stamped on the image. |
| `report.py` | Writes `report.md`: run settings, headline table (best tok/s within the SLO, cost, peak), charts, a per-endpoint table for every level, cluster metrics, quantization quality (`quality.json`), autoscaling (`scaling.csv`) and method notes. |
| `merge.py` | Combines runs of endpoints benchmarked one at a time (on one GPU, as the Nautilus job does) into one run: refuses runs with a different mode, workload or load levels, or the same endpoint twice; copies per-request logs, merges the quality checks and writes a fresh report. |
| `scaling.py` | Polls `kubectl get deploy` and writes a CSV timeline of replicas and ready pods while a load test runs. |
| `cli.py` | Typer commands: `bench` (quick ad-hoc test), `sweep`, `report`, `quality`, `merge`, `fake-server`, `watch-scaling`, `cost`. |

## `configs/`

| File | Purpose |
|---|---|
| `sweep-fake.yaml` | Two fake engines (faster "q4-sim", slower "f16-sim") for a dry run with no model or cluster. |
| `sweep-laptop.yaml` | llama.cpp Q4_K_M vs F16 on the kind cluster, through NodePorts 30081 and 30082. Concurrency 1–4, loose CPU SLOs, Prometheus attached. Has a commented Ollama endpoint for use without Kubernetes. |
| `sweep-gpu.yaml` | vLLM FP16 vs vLLM AWQ vs llama.cpp Q4 CUDA, concurrency 1–64, tight GPU SLOs. Has an open-loop alternative. |
| `sweep-nautilus.yaml` | The same three engines on Nautilus, in the order the job runs them. Endpoints are localhost, one port per engine, because the load generator runs in the engines' pod (`nautilus/bench-job.yaml`). |
| `pricing.yaml` | Hourly prices per hardware key. The laptop entry counts electricity only. The GPU entries, including `nautilus-gpu` (Nautilus is free for research; use a cloud VM with the same GPU as the reference), are left empty on purpose: fill in a current price. The fake entry is an arbitrary $1/h for tests. |

## `k8s/`: manifests (kustomize)

| Path | Purpose |
|---|---|
| `base/` | The `llm-serving` namespace. |
| `llamacpp/` | Shared llama.cpp server: Deployment (init container downloads the GGUF into a PVC; server args come from a ConfigMap; startup, readiness and liveness probes on `/health`; `--metrics` enabled), Service, PVC, CPU HPA (1–2 replicas), and the `llamacpp-model` ConfigMap generator (model URL, file, alias, context size, parallel slots, threads). |
| `vllm/` | Shared vLLM server: Deployment (one GPU, `/dev/shm` in memory, HF cache PVC, optional `hf-token` secret, Recreate strategy), Service, PVC, KEDA ScaledObject on queue depth, `kustomizeconfig.yaml` (teaches kustomize that `scaleTargetRef.name` names a Deployment), and the `vllm-model` ConfigMap generator. |
| `variants/llamacpp-q4` | Q4_K_M GGUF, name suffix `-q4`, label `variant=q4`. |
| `variants/llamacpp-f16` | FP16 GGUF, more memory, suffix `-f16`. |
| `variants/llamacpp-q4-cuda` | CUDA image, all layers on the GPU, 16 parallel slots, GPU resources and toleration. |
| `variants/vllm-fp16` | FP16 weights; KEDA query filtered to `variant="fp16"`. |
| `variants/vllm-awq` | Qwen's AWQ INT4 checkpoint; KEDA query filtered to `variant="awq"`. |
| `assistant/` | ARA Deployment (non-root, read-only root filesystem, `/tmp` emptyDir, probes on `/healthz`), Service, and a ConfigMap from `ara-k8s.yaml` (a copy of ARA's `configs/k8s.yaml`, checked equal by a test). |
| `monitoring/podmonitor.yaml` | Scrapes every pod labeled `llm-serving/metrics=true` on port `http` every 5 s, and copies the `engine`, `variant` and `app` labels onto the series. |
| `monitoring/prometheusrule.yaml` | Recording rules (output tok/s, queue depth, vLLM p95 TTFT, ARA p95 latency) and alerts (queue backlog, high TTFT, restarts, guardrail spike). |
| `monitoring/dashboards/llm-serving.json` | Grafana dashboard, generated by `scripts/make_dashboard.py`, loaded through a ConfigMap labeled `grafana_dashboard=1`. |
| `monitoring/kustomization.yaml` | The two monitoring objects plus the dashboard ConfigMap generator. |
| `overlays/laptop` | Namespace, Q4, F16 and monitoring; NodePorts 30081 and 30082. |
| `overlays/laptop-assistant` | Namespace, Q4, ARA and monitoring; NodePorts 30081 and 30080. |
| `overlays/gpu` | Namespace, vLLM FP16, vLLM AWQ, llama.cpp CUDA and monitoring (needs 3 GPUs or time-slicing). |

## `cluster/`

| File | Purpose |
|---|---|
| `kind-config.yaml` | One-node kind cluster with NodePorts 30080–30083 mapped to 127.0.0.1. |
| `helm/kube-prometheus-stack.yaml` | Helm values: release name `kps`, picks up monitors and rules from every namespace, Grafana dashboard sidecar for all namespaces, generated admin password, alertmanager and control-plane scrapes off, small resource requests. |

## `scripts/`

| File | Purpose |
|---|---|
| `cluster_up.sh` | Checks the tools, creates the kind cluster, runs `install_addons.sh`. |
| `install_addons.sh` | Helm installs kube-prometheus-stack and metrics-server (insecure TLS, for kind only), and KEDA when `WITH_KEDA=1`. Works on any cluster context. |
| `deploy.sh` | `deploy.sh <overlay>` or `deploy.sh variant <name>`; waits for every rollout, then lists pods, services and HPAs. |
| `build_ara_image.sh` | Builds `ara:local` from `../agentic-research-assistant` and loads it into kind. |
| `port_forward.sh` | Forwards Prometheus, Grafana and any GPU-variant services; prints how to read the Grafana password. |
| `cluster_down.sh` | Deletes the kind cluster. |
| `quantize_gguf.sh` | Downloads the HF model, converts it to F16 GGUF, quantizes it to Q4_K_M with llama.cpp's tools image, and measures WikiText-2 perplexity for both. |
| `quantize_gptq.py` | INT4 (W4A16) GPTQ quantization with llm-compressor, for serving your own INT4 model with vLLM (needs a CUDA GPU). |
| `make_dashboard.py` | Generates the Grafana dashboard JSON from a compact panel list (inference servers, cluster, assistant). |

## `nautilus/`: the GPU comparison as one Nautilus job

| File | Purpose |
|---|---|
| `run.sh` | `submit [ENGINE...]`, `logs`, `status`, `gpus`, `fetch` and `stop` for the comparison on Nautilus, the same commands as the other three projects. Declares what the job needs from a GPU (compute capability 8.0 or newer and 15 GB, about 14 models), the pod's size for `gpus`, and the engines in their order; refuses unknown engine names. |
| `nrp.sh` | Shared Nautilus helpers (the same file ships in all four projects), sourced by `run.sh`: settings (`NRP_NAMESPACE`, `NRP_GPU`, `NRP_GPU_MAX_GB`, `NRP_STORAGE_CLASS`, `NRP_PVC`), the GPU rule from the job's needs, the shared volume, the code ConfigMap owned by its Job, logs that wait for the pod, and `fetch` with each pod's node, GPU and image digests. |
| `bench-job.yaml` | The Job: one pod, one GPU. The three engines are init containers, run one at a time in the order of `sweep-nautilus.yaml`, each under the same wrapper: start the server, stop it once `engines.py` has marked the engine DONE or SKIPPED, and mark it SKIPPED if the server exits first. vLLM is pinned to the first A10 run's image digest; a `curl` init container downloads llama.cpp's GGUF once. `engines.py` is a native sidecar whose startup probe holds the engines back until it is set up. Requests equal limits; weights and pip packages are cached on the shared volume; one retry; the 6-hour limit counts from when a node takes the pod. |
| `engines.py` | The load generator's driver, inside the pod: for each engine, waits until its server answers on localhost (at most 90 minutes), runs `servebench sweep` and `quality` against it, and leaves a DONE or SKIPPED marker (with the reason) in the engine's results folder. Then merges the measured engines into one run with an `environment.txt` (node, GPU, what was skipped and why) and writes the summary that the Job's main container prints. Skips engines measured before a retry, never exits as a sidecar, and on an error marks the remaining engines SKIPPED so the pod can end. |
| `gpus.py` | `run.sh gpus`: what GPUs are free on Nautilus right now, per GPU model, and how many could take the job's pod (6 CPUs, 20 GiB while an engine runs: `POD_CPU`, `POD_MEM_GB` in `run.sh`). Nautilus users cannot see other namespaces' pods, but the cluster's Prometheus is public; the script subtracts the running pods' requests from each node's allocatable GPUs, CPU and memory, leaves out nodes that are tainted for a group, cordoned or down, and checks GPU generation and memory (from `kubectl get nodes`) against the needs. Flags set other needs, `--all` lists every model. Also lists the big GPUs (A100, H100, H200, GH200), which are requested by type and open to a namespace without quota only with the preemptible `opportunistic` priority class. Standard library only; the same file ships in all four projects. |

## `tests/`

| File | Purpose |
|---|---|
| `conftest.py` | `root` fixture (the repository folder). |
| `test_metrics_cost.py` | TPOT definition, throughput, percentile, goodput and SLO math; errors count against the SLO; the cost formula; best-level selection. |
| `test_fake_sweep.py` | The load generator against a fake server (TTFT, ITL, token counts), and a full sweep end to end: batching raises throughput and slows tokens, the faster model is faster, and the report, charts and JSONL files are written and marked SIMULATION. Merging runs of single endpoints: both endpoints and their logs end up in one run, agreement is recomputed, and runs with a different workload or a repeated endpoint are refused. |
| `test_quality.py` | Generated questions are deterministic and correct; number extraction; accuracy, per-kind accuracy and agreement against a mock transport; merging checks recomputes agreement and refuses checks on different questions. |
| `test_nautilus_gpus.py` | The free-GPU arithmetic of `nautilus/gpus.py` on made-up nodes (closed nodes, full nodes, nodes with a free GPU but no CPU or memory left, big GPUs counted by their own resource), and that its default pod size is the job's (`POD_CPU`, `POD_MEM_GB`). |
| `test_nautilus.py` | The Nautilus job. The real `nrp_render` in bash: no placeholder left, requests equal limits, one GPU per engine and one for the pod, the pod's size by Kubernetes' rule for sidecars equals `run.sh`'s, the sidecar is native with a startup probe, the GPU rule, the volumes. The engines match `sweep-nautilus.yaml` and `run.sh` (names, order, ports) and the kind manifests (models, dtype, context, parallel slots, GGUF). The engine wrapper in bash: a measured engine is not started, a running server is stopped once measured, a server that dies marks its engine SKIPPED. `engines.py` against fake servers: two engines measured and merged, an engine that never answers skipped, a retry measures nothing twice, and choosing one engine skips the others. |
| `test_manifests.py` | Renders every overlay and variant and checks namespaces, selectors, scrape labels, probes, the `http` port, PVC and ConfigMap references, HPA and ScaledObject targets, and KEDA query variants. Also checks that the CPU and CUDA variants differ, that the dashboard JSON is valid and matches the generator, and that the ARA ConfigMap matches the ARA repo. |
