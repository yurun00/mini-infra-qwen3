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
| `paged-kv-cache(block_size=16,prefix_caching)+continuous-batching+mrr=16+ragged-batch(token_budget=512)+flash-attention+cuda-graph(full-and-piecewise)+speculative(draft-model,model=Qwen/Qwen3-0.6B,k=4) (v0.15.0)` | 353.3 (`64.3 QPS`) | 1181.4 | 39.3 (`3.3 QPS`) | 295.4 (`6.6 QPS`) | `6.6 QPS` (300.9 tok/s) | — | 68.5% | 9.72 GiB (44%) |

## 二、到达率饱和拐点与 SLO Goodput (Online Serving Load Sweep & SLO)

![Online Serving Load Sweep & SLO](./qps_load_sweep_and_slo.png)

## 三、用户交互速度与硬件效率 (User Interactivity & Hardware Efficiency)

![User Interactivity & Hardware Efficiency](./qps_interactivity_and_efficiency.png)

## 四、全扫描点详细测量数据 (Operating Points)

| Offered QPS | Output (tok/s) | Total (tok/s) | Interactivity (tok/s/u) | TTFT P50/P95/P99 (ms) | TPOT P50/P95/P99 (ms) | ITL P95/P99/Max (ms) | E2E P50/P95/P99 (ms) | SLO Att. | Goodput (tok/s) | Decode MBU | VRAM (GiB) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `3.3 QPS` | 169.8 | 567.9 | 39.3 | 150.3 / 261.7 / 261.7 | 25.4 / 41.3 / 53.0 | 97.2 / 118.2 / 127.2 | 1575 / 2727 / 2967 | 96.9% | 166.7 | 68.5% | 9.71 |
| `6.6 QPS` | 300.9 | 1006.3 | 34.6 | 167.1 / 291.5 / 304.3 | 28.9 / 46.5 / 64.1 | 112.8 / 157.1 / 161.4 | 1866 / 3202 / 3524 | 96.9% | 295.4 | 65.1% | 9.71 |
| `13.2 QPS` | 345.2 | 1154.4 | 33.3 | 394.2 / 1422.8 / 1429.4 | 30.1 / 49.4 / 64.4 | 112.2 / 164.6 / 173.9 | 2528 / 3465 / 3740 | 68.8% | 251.8 | 64.7% | 9.72 |
| `26.3 QPS` | 352.2 | 1177.7 | 33.3 | 560.1 / 2347.2 / 2381.7 | 30.0 / 49.2 / 67.3 | 116.7 / 167.3 / 170.9 | 3044 / 3863 / 4333 | 50.0% | 190.9 | 64.5% | 9.72 |
| `64.3 QPS` | 353.3 | 1181.4 | 33.4 | 735.1 / 2964.0 / 3005.1 | 29.9 / 48.9 / 67.3 | 116.1 / 165.2 / 169.8 | 3380 / 4492 / 4894 | 50.0% | 191.5 | 64.5% | 9.72 |

## 五、基线相对对比 (Suite Comparisons)

| Workload | Candidate | Metric | Baseline | Candidate | Change |
| :--- | :--- | :--- | :-: | :-: | :-: |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `throughput` | 169.90 | 300.84 | throughput +77.1% |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TTFT-p95` | 260.70 | 281.39 | speedup 0.93x |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TPOT-p95` | 41.26 | 46.26 | speedup 0.89x |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `SLO-attainment` | 0.97 | 0.97 | SLO-attainment +0.0% |
| `poisson_interval_200ms` | `workload=poisson_interval_200ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `goodput` | 166.81 | 295.37 | goodput +77.1% |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `throughput` | 169.90 | 345.06 | throughput +103.1% |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TTFT-p95` | 260.70 | 1424.65 | speedup 0.18x |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TPOT-p95` | 41.26 | 49.38 | speedup 0.84x |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `SLO-attainment` | 0.97 | 0.69 | SLO-attainment -29.0% |
| `poisson_interval_100ms` | `workload=poisson_interval_100ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `goodput` | 166.81 | 251.74 | goodput +50.9% |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `throughput` | 169.90 | 352.41 | throughput +107.4% |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TTFT-p95` | 260.70 | 2350.09 | speedup 0.11x |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TPOT-p95` | 41.26 | 49.23 | speedup 0.84x |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `SLO-attainment` | 0.97 | 0.50 | SLO-attainment -48.4% |
| `poisson_interval_50ms` | `workload=poisson_interval_50ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `goodput` | 166.81 | 190.99 | goodput +14.5% |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `throughput` | 169.90 | 353.18 | throughput +107.9% |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TTFT-p95` | 260.70 | 2966.11 | speedup 0.09x |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TPOT-p95` | 41.26 | 48.93 | speedup 0.84x |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `SLO-attainment` | 0.97 | 0.50 | SLO-attainment -48.4% |
| `poisson_interval_20ms` | `workload=poisson_interval_20ms/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `goodput` | 166.81 | 191.41 | goodput +14.7% |
