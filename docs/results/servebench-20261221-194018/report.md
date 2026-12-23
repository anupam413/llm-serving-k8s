# LLM serving benchmark: run `servebench-20261221-194018`

- **Date:** 2026-12-22 02:07:14
- **Load:** closed loop (fixed number of concurrent users), 128 requests per level after 4 warm-up requests
- **Requests:** ~512 input tokens, 256 output tokens (EOS ignored, so every request generates the same length), temperature 0.0
- **SLO:** p95 TTFT <= 1000 ms and p95 TPOT <= 50 ms, no errors

## Headline

| Endpoint | Engine | Weights | Hardware | Best tok/s within SLO | USD / 1M output tokens | Peak tok/s (any latency) |
|---|---|---|---|---:|---:|---:|
| vllm-fp16 | vllm | fp16 | nautilus-gpu | 4898.37 | n/a | 4898.37 |
| vllm-awq | vllm | awq-int4 | nautilus-gpu | 6358.63 | n/a | 6358.63 |
| llamacpp-q4-cuda | llamacpp | q4_k_m | nautilus-gpu | 1249.19 | n/a | 1249.19 |

![Throughput vs latency](throughput_vs_latency.png)

![Latency under load](latency_vs_load.png)

![Cost per 1M tokens](cost_per_1m.png)

Cost per 1M output tokens = hourly price / (output tokens per second x 3600) x 1,000,000, taken at the highest-throughput level that meets the SLO, and assuming the server is kept that busy. Idle time raises the real cost in proportion.

- Pricing note: nautilus-gpu: Nautilus is free for research. Set the on-demand price of a cloud VM with the same GPU (NRP_GPU) to quote a comparable cost.

## vllm-fp16

| concurrency | req/s | out tok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | e2e p95 (s) | errors | goodput (req/s) | SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.4715 | 120.7 | 31 | 33 | 8 | 8 | 2.127 | 0% | 0.4715 | yes |
| 4 | 1.8426 | 471.71 | 33 | 40 | 8 | 8 | 2.176 | 0% | 1.8426 | yes |
| 8 | 3.5261 | 902.68 | 41 | 60 | 9 | 9 | 2.281 | 0% | 3.5261 | yes |
| 16 | 6.6163 | 1693.78 | 52 | 148 | 9 | 9 | 2.493 | 0% | 6.6163 | yes |
| 32 | 11.236 | 2876.42 | 127 | 157 | 11 | 11 | 2.868 | 0% | 11.236 | yes |
| 64 | 19.1343 | 4898.37 | 274 | 352 | 12 | 12 | 3.406 | 0% | 19.1343 | yes |

## vllm-awq

| concurrency | req/s | out tok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | e2e p95 (s) | errors | goodput (req/s) | SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.9488 | 242.9 | 31 | 33 | 4 | 4 | 1.064 | 0% | 0.9488 | yes |
| 4 | 3.703 | 947.96 | 27 | 33 | 4 | 4 | 1.087 | 0% | 3.703 | yes |
| 8 | 6.9461 | 1778.19 | 39 | 58 | 4 | 4 | 1.168 | 0% | 6.9461 | yes |
| 16 | 11.957 | 3061.0 | 51 | 140 | 5 | 5 | 1.397 | 0% | 11.957 | yes |
| 32 | 19.0436 | 4875.17 | 129 | 172 | 6 | 6 | 1.707 | 0% | 19.0436 | yes |
| 64 | 24.8384 | 6358.63 | 271 | 306 | 9 | 9 | 2.593 | 0% | 24.8384 | yes |

## llamacpp-q4-cuda

| concurrency | req/s | out tok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | e2e p95 (s) | errors | goodput (req/s) | SLO |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.9932 | 254.27 | 51 | 56 | 4 | 4 | 1.017 | 0% | 0.9932 | yes |
| 4 | 2.332 | 597.0 | 117 | 218 | 6 | 6 | 1.809 | 0% | 2.332 | yes |
| 8 | 3.049 | 780.55 | 100 | 161 | 10 | 10 | 2.695 | 0% | 3.049 | yes |
| 16 | 4.8796 | 1249.19 | 184 | 212 | 12 | 12 | 3.389 | 0% | 4.8796 | yes |
| 32 | 4.5994 | 1177.44 | 3,645 | 3,924 | 13 | 13 | 7.299 | 0% | 0.5749 | no |
| 64 | 4.3345 | 1109.63 | 11,397 | 11,622 | 14 | 14 | 15.166 | 0% | 0.5418 | no |

## Quantization quality check

60 generated questions with known integer answers, greedy decoding.

| Endpoint | Weights | Accuracy |
|---|---|---:|
| vllm-fp16 | fp16 | 86.7% |
| vllm-awq | awq-int4 | 73.3% |
| llamacpp-q4-cuda | q4_k_m | 83.3% |

Agreement between endpoints (same answer, right or wrong): vllm-fp16 vs vllm-awq 73.3%, vllm-fp16 vs llamacpp-q4-cuda 91.7%, vllm-awq vs llamacpp-q4-cuda 75.0%

## Method notes

- TTFT = time from sending the request to the first streamed content token. TPOT = (end-to-end - TTFT) / (output tokens - 1). ITL = every gap between streamed chunks.
- Every endpoint gets the same prompts in the same order (fixed seed). Warm-up requests are not counted.
- Goodput counts only requests that individually meet both latency targets.
- One run per level: repeat the sweep and compare before drawing fine-grained conclusions.
