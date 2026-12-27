# Qwen/Qwen3-4B — 在线到达率压测与 SLO 报告 (Online Serving Load Sweep & SLO)

## 实验环境与评测口径 (Experiment Environment & Methodology)

| 维度 | 配置与实测环境 |
| :--- | :--- |
| **Target Model** | `Qwen/Qwen3-4B` · `float16` · rev `1cfa9a720891` · 4.02B (36L / 32Q / 8KV / d=128) |
| **Hardware** | NVIDIA L4 · VRAM `22.0 GiB` · Peak `300 GB/s` / `121 TFLOPS` · SM `2040 MHz` · Driver `580.196.07` |
| **Software Stack** | PyTorch `2.14.1+cu130` · CUDA `13.0` · Triton `3.8.0` · Python `3.10.12` |
| **Protocol** | `warmup=1`, `repeats=3`, 聚合口径：`median ± std` |
| **Correctness Gate** | ✅ Passed (match `100.0%`)（golden 逐 token / 首 token logits 门禁） |
| **Revision** | `73577f0` (clean) |

- **套件规范**：`arrival-rate-slo-sweep`
- **扫描维度**：Offered QPS Sweep (mrr=16)
- **SLO 约束口径**：TTFT ≤ `1000 ms` · TPOT ≤ `50 ms/tok` (≥ `20.0 tok/s/user`)
- **并发上限 (`max_running_requests`)**：`mrr=16`

## 一、核心 Serving KPI 摘要 (Headline Serving KPIs)

| 配置 / 系列 | Peak Output (tok/s) | Peak Total (tok/s) | Best Interactivity (tok/s/user) | Peak Goodput (tok/s) | Max Load @ ≥90% SLO | Max Load @ ≥99% SLO | Peak Decode MBU | Peak VRAM |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `paged-kv-cache(block_size=16,prefix_caching)+continuous-batching+mrr=16+ragged-batch(token_budget=512)+flash-attention+cuda-graph(full-and-piecewise) (v0.14.0)` | 270.7 (`26.3 QPS`) | 905.1 | 25.0 (`3.3 QPS`) | 248.5 (`6.6 QPS`) | `6.6 QPS` (248.5 tok/s) | `6.6 QPS` (248.5 tok/s) | 71.9% | 8.14 GiB (37%) |

## 二、到达率饱和拐点与 SLO Goodput (Online Serving Load Sweep & SLO)

![Online Serving Load Sweep & SLO](./qps_load_sweep_and_slo.png)

## 三、用户交互速度与硬件效率 (User Interactivity & Hardware Efficiency)

![User Interactivity & Hardware Efficiency](./qps_interactivity_and_efficiency.png)

## 四、全扫描点详细测量数据 (Operating Points)

| Offered QPS | Output (tok/s) | Total (tok/s) | Interactivity (tok/s/u) | TTFT P50/P95/P99 (ms) | TPOT P50/P95/P99 (ms) | ITL P95/P99/Max (ms) | E2E P50/P95/P99 (ms) | SLO Att. | Goodput (tok/s) | Decode MBU | VRAM (GiB) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `3.3 QPS` | 160.8 | 537.6 | 25.0 | 77.7 / 166.4 / 166.4 | 40.0 / 42.7 / 42.9 | 54.1 / 64.1 / 78.7 | 2219 / 3791 / 3837 | 100.0% | 160.8 | 71.9% | 8.14 |
| `6.6 QPS` | 248.5 | 830.9 | 23.3 | 92.3 / 284.8 / 340.0 | 42.9 / 45.0 / 45.2 | 61.7 / 69.5 / 78.0 | 2379 / 4034 / 4043 | 100.0% | 248.5 | 71.8% | 8.14 |
| `13.2 QPS` | 270.2 | 903.6 | 23.4 | 178.3 / 2014.4 / 2018.4 | 42.7 / 45.9 / 46.1 | 61.3 / 91.6 / 92.8 | 3426 / 4382 / 4970 | 50.0% | 146.4 | 71.7% | 8.14 |
| `26.3 QPS` | 270.7 | 905.1 | 23.6 | 310.5 / 2879.5 / 2990.7 | 42.3 / 46.3 / 46.4 | 61.3 / 114.5 / 119.4 | 3788 / 5083 / 5933 | 50.0% | 146.7 | 71.7% | 8.14 |
| `64.3 QPS` | 270.3 | 904.0 | 23.5 | 456.7 / 3562.6 / 3614.5 | 42.5 / 46.3 / 46.3 | 61.0 / 108.3 / 121.8 | 3906 / 5788 / 6519 | 50.0% | 146.5 | 71.7% | 8.14 |

## 五、基线相对对比 (Suite Comparisons)

| Workload | Candidate | Metric | Baseline | Candidate | Change |
| :--- | :--- | :--- | :-: | :-: | :-: |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `throughput` | 160.83 | 248.52 | throughput +54.5% |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TTFT-p95` | 166.69 | 283.79 | speedup 0.59x |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TPOT-p95` | 42.64 | 45.01 | speedup 0.95x |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `SLO-attainment` | 1.00 | 1.00 | SLO-attainment +0.0% |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `goodput` | 160.83 | 248.52 | goodput +54.5% |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `throughput` | 160.83 | 270.23 | throughput +68.0% |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TTFT-p95` | 166.69 | 2014.87 | speedup 0.08x |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TPOT-p95` | 42.64 | 45.96 | speedup 0.93x |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `SLO-attainment` | 1.00 | 0.50 | SLO-attainment -50.0% |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `goodput` | 160.83 | 146.45 | goodput -8.9% |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `throughput` | 160.83 | 270.60 | throughput +68.3% |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TTFT-p95` | 166.69 | 2879.62 | speedup 0.06x |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TPOT-p95` | 42.64 | 46.33 | speedup 0.92x |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `SLO-attainment` | 1.00 | 0.50 | SLO-attainment -50.0% |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `goodput` | 160.83 | 146.65 | goodput -8.8% |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `throughput` | 160.83 | 270.44 | throughput +68.2% |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TTFT-p95` | 166.69 | 3561.31 | speedup 0.05x |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `TPOT-p95` | 42.64 | 46.30 | speedup 0.92x |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `SLO-attainment` | 1.00 | 0.50 | SLO-attainment -50.0% |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise` | `goodput` | 160.83 | 146.57 | goodput -8.9% |
