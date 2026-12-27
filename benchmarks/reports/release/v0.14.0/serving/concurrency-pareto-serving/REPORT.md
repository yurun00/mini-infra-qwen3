# Qwen/Qwen3-4B — 并发扩展与 Pareto 前沿报告 (Concurrency Scaling & Pareto Frontier)

## 实验环境与评测口径 (Experiment Environment & Methodology)

| 维度 | 配置与实测环境 |
| :--- | :--- |
| **Target Model** | `Qwen/Qwen3-4B` · `float16` · rev `1cfa9a720891` · 4.02B (36L / 32Q / 8KV / d=128) |
| **Hardware** | NVIDIA L4 · VRAM `22.0 GiB` · Peak `300 GB/s` / `121 TFLOPS` · SM `2040 MHz` · Driver `580.196.07` |
| **Software Stack** | PyTorch `2.14.1+cu130` · CUDA `13.0` · Triton `3.8.0` · Python `3.10.12` |
| **Protocol** | `warmup=1`, `repeats=3`, 聚合口径：`median ± std` |
| **Correctness Gate** | ✅ Passed (match `100.0%`)（golden 逐 token / 首 token logits 门禁） |
| **Revision** | `73577f0` (clean) |

- **套件规范**：`concurrency-pareto-serving`
- **扫描维度**：Concurrency Sweep (mrr=1..32)
- **SLO 约束口径**：TTFT ≤ `1000 ms` · TPOT ≤ `50 ms/tok` (≥ `20.0 tok/s/user`)

## 一、核心 Serving KPI 摘要 (Headline Serving KPIs)

| 配置 / 系列 | Peak Output (tok/s) | Peak Total (tok/s) | Best Interactivity (tok/s/user) | Peak Goodput (tok/s) | Max Load @ ≥90% SLO | Max Load @ ≥99% SLO | Peak Decode MBU | Peak VRAM |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `paged-kv-cache(block_size=16,prefix_caching)+continuous-batching+ragged-batch(token_budget=512)+flash-attention+cuda-graph(full-and-piecewise) (v0.14.0)` | 384.7 (`mrr=32`) | 1393.2 | 27.6 (`mrr=1`) | 171.3 (`mrr=32`) | — | — | 74.5% | 8.57 GiB (39%) |

## 二、吞吐–延迟与交互速度 Pareto 前沿 (Pareto & Interactivity)

![Pareto & Interactivity](./pareto_and_interactivity.png)

## 三、并发扩展与 SLO Goodput (Concurrency Scaling & SLO)

![Concurrency Scaling & SLO](./concurrency_scaling_and_slo.png)

## 四、全扫描点详细测量数据 (Operating Points)

| Concurrency (`mrr`) | Output (tok/s) | Total (tok/s) | Interactivity (tok/s/u) | TTFT P50/P95/P99 (ms) | TPOT P50/P95/P99 (ms) | ITL P95/P99/Max (ms) | E2E P50/P95/P99 (ms) | SLO Att. | Goodput (tok/s) | Decode MBU | VRAM (GiB) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `mrr=1` | 27.4 | 99.1 | 27.6 | 30451.6 / 62955.4 / 65507.1 | 36.3 / 36.5 / 36.6 | 36.6 / 37.9 / 39.8 | 33482 / 65462 / 68141 | 3.1% | 0.7 | 74.5% | 7.62 |
| `mrr=2` | 52.3 | 189.3 | 26.8 | 15568.0 / 31803.5 / 33000.6 | 37.3 / 37.6 / 37.8 | 38.3 / 48.2 / 63.7 | 18709 / 34365 / 35665 | 6.2% | 2.4 | 73.3% | 7.67 |
| `mrr=4` | 100.0 | 362.3 | 26.1 | 7316.7 / 15465.6 / 15627.3 | 38.3 / 38.9 / 38.9 | 41.2 / 61.2 / 71.4 | 10491 / 18342 / 18634 | 12.5% | 12.2 | 72.9% | 7.75 |
| `mrr=8` | 172.3 | 623.9 | 24.8 | 3187.1 / 7548.5 / 8092.6 | 40.3 / 41.9 / 41.9 | 54.5 / 66.1 / 119.3 | 6088 / 10568 / 10821 | 25.0% | 40.3 | 72.3% | 7.93 |
| `mrr=16` | 251.5 | 910.9 | 22.7 | 540.8 / 4188.8 / 4242.3 | 44.0 / 48.6 / 48.7 | 68.0 / 113.5 / 119.2 | 4189 / 7010 / 7411 | 50.0% | 123.7 | 71.8% | 8.18 |
| `mrr=32` | 384.7 | 1393.2 | 20.4 | 592.7 / 1168.6 / 1168.6 | 48.9 / 61.6 / 61.9 | 114.8 / 119.6 / 122.1 | 3312 / 4773 / 4846 | 40.6% | 171.3 | 69.5% | 8.57 |

## 五、基线相对对比 (Suite Comparisons)

| Workload | Candidate | Metric | Baseline | Candidate | Change |
| :--- | :--- | :--- | :-: | :-: | :-: |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `throughput` | 27.36 | 52.26 | throughput +91.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TTFT-p95` | 62953.90 | 31804.74 | speedup 1.98x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TPOT-p95` | 36.53 | 37.58 | speedup 0.97x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `ITL-p95` | 36.59 | 38.27 | speedup 0.96x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `SLO-attainment` | 0.03 | 0.06 | SLO-attainment +100.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `goodput` | 0.66 | 2.36 | goodput +256.6% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `throughput` | 27.36 | 100.03 | throughput +265.6% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TTFT-p95` | 62953.90 | 15466.51 | speedup 4.07x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TPOT-p95` | 36.53 | 38.90 | speedup 0.94x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `ITL-p95` | 36.59 | 41.13 | speedup 0.89x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `SLO-attainment` | 0.03 | 0.12 | SLO-attainment +300.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `goodput` | 0.66 | 12.18 | goodput +1744.5% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `throughput` | 27.36 | 172.22 | throughput +529.5% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TTFT-p95` | 62953.90 | 7551.07 | speedup 8.34x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TPOT-p95` | 36.53 | 41.87 | speedup 0.87x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `ITL-p95` | 36.59 | 54.42 | speedup 0.67x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `SLO-attainment` | 0.03 | 0.25 | SLO-attainment +700.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `goodput` | 0.66 | 40.28 | goodput +5999.6% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `throughput` | 27.36 | 251.50 | throughput +819.3% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TTFT-p95` | 62953.90 | 4189.47 | speedup 15.03x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TPOT-p95` | 36.53 | 48.67 | speedup 0.75x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `ITL-p95` | 36.59 | 67.84 | speedup 0.54x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `SLO-attainment` | 0.03 | 0.50 | SLO-attainment +1500.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `goodput` | 0.66 | 123.72 | goodput +18633.9% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `throughput` | 27.36 | 384.59 | throughput +1305.9% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TTFT-p95` | 62953.90 | 1170.30 | speedup 53.79x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TPOT-p95` | 36.53 | 61.64 | speedup 0.59x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `ITL-p95` | 36.59 | 114.87 | speedup 0.32x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `SLO-attainment` | 0.03 | 0.41 | SLO-attainment +1200.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `goodput` | 0.66 | 171.25 | goodput +25830.2% |
