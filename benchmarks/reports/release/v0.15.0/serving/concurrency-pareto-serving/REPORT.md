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
| `paged-kv-cache(block_size=16,prefix_caching)+continuous-batching+ragged-batch(token_budget=512)+flash-attention+cuda-graph(full-and-piecewise)+speculative(draft-model,model=Qwen/Qwen3-0.6B,k=4) (v0.15.0)` | 440.6 (`mrr=32`) | 1595.6 | 48.7 (`mrr=1`) | 199.8 (`mrr=32`) | — | — | 72.4% | 10.48 GiB (48%) |

## 二、吞吐–延迟与交互速度 Pareto 前沿 (Pareto & Interactivity)

![Pareto & Interactivity](./pareto_and_interactivity.png)

## 三、并发扩展与 SLO Goodput (Concurrency Scaling & SLO)

![Concurrency Scaling & SLO](./concurrency_scaling_and_slo.png)

## 四、全扫描点详细测量数据 (Operating Points)

| Concurrency (`mrr`) | Output (tok/s) | Total (tok/s) | Interactivity (tok/s/u) | TTFT P50/P95/P99 (ms) | TPOT P50/P95/P99 (ms) | ITL P95/P99/Max (ms) | E2E P50/P95/P99 (ms) | SLO Att. | Goodput (tok/s) | Decode MBU | VRAM (GiB) |
| :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `mrr=1` | 46.0 | 166.7 | 48.7 | 17493.1 / 37083.2 / 38991.7 | 20.5 / 27.5 / 28.8 | 69.4 / 70.4 / 72.1 | 19714 / 38912 / 40489 | 6.2% | 2.1 | 72.4% | 8.78 |
| `mrr=2` | 84.9 | 307.3 | 46.0 | 9415.4 / 20091.7 / 20173.3 | 21.7 / 30.3 / 30.9 | 71.7 / 85.3 / 126.4 | 11530 / 21793 / 21967 | 9.4% | 7.9 | 71.6% | 8.86 |
| `mrr=4` | 153.7 | 556.7 | 43.0 | 4686.4 / 10167.4 / 10326.4 | 23.3 / 34.4 / 34.4 | 75.9 / 109.3 / 156.5 | 6885 / 12022 / 12128 | 12.5% | 18.7 | 68.7% | 9.01 |
| `mrr=8` | 238.8 | 864.9 | 38.6 | 2697.4 / 5852.6 / 5852.6 | 25.9 / 37.6 / 38.7 | 107.6 / 131.4 / 167.2 | 4099 / 7563 / 7805 | 25.0% | 55.9 | 66.1% | 9.32 |
| `mrr=16` | 337.7 | 1222.9 | 32.6 | 820.4 / 3488.1 / 3590.6 | 30.7 / 45.7 / 47.2 | 132.5 / 165.3 / 168.2 | 3488 / 5346 / 5520 | 50.0% | 166.1 | 65.0% | 9.79 |
| `mrr=32` | 440.6 | 1595.6 | 26.0 | 835.7 / 1873.7 / 1998.8 | 38.5 / 51.4 / 60.8 | 171.8 / 178.7 / 178.7 | 3094 / 4231 / 4231 | 43.8% | 199.8 | 60.9% | 10.48 |

## 五、基线相对对比 (Suite Comparisons)

| Workload | Candidate | Metric | Baseline | Candidate | Change |
| :--- | :--- | :--- | :-: | :-: | :-: |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `throughput` | 46.07 | 84.83 | throughput +84.1% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TTFT-p95` | 37056.27 | 20096.13 | speedup 1.84x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TPOT-p95` | 27.53 | 30.36 | speedup 0.91x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `ITL-p95` | 69.36 | 71.70 | speedup 0.97x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `SLO-attainment` | 0.06 | 0.09 | SLO-attainment +50.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=2/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `goodput` | 2.08 | 7.92 | goodput +281.4% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `throughput` | 46.07 | 153.56 | throughput +233.3% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TTFT-p95` | 37056.27 | 10178.04 | speedup 3.64x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TPOT-p95` | 27.53 | 34.36 | speedup 0.80x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `ITL-p95` | 69.36 | 76.03 | speedup 0.91x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `SLO-attainment` | 0.06 | 0.12 | SLO-attainment +100.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=4/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `goodput` | 2.08 | 18.70 | goodput +800.7% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `throughput` | 46.07 | 238.23 | throughput +417.1% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TTFT-p95` | 37056.27 | 5867.75 | speedup 6.32x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TPOT-p95` | 27.53 | 37.62 | speedup 0.73x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `ITL-p95` | 69.36 | 108.61 | speedup 0.64x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `SLO-attainment` | 0.06 | 0.25 | SLO-attainment +300.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=8/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `goodput` | 2.08 | 55.72 | goodput +2584.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `throughput` | 46.07 | 337.03 | throughput +631.5% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TTFT-p95` | 37056.27 | 3487.99 | speedup 10.62x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TPOT-p95` | 27.53 | 45.78 | speedup 0.60x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `ITL-p95` | 69.36 | 132.76 | speedup 0.52x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `SLO-attainment` | 0.06 | 0.50 | SLO-attainment +700.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=16/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `goodput` | 2.08 | 165.80 | goodput +7886.0% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `throughput` | 46.07 | 440.93 | throughput +857.1% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TTFT-p95` | 37056.27 | 1873.16 | speedup 19.78x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `TPOT-p95` | 27.53 | 51.41 | speedup 0.54x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `ITL-p95` | 69.36 | 172.13 | speedup 0.40x |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `SLO-attainment` | 0.06 | 0.46 | SLO-attainment +633.3% |
| `pareto_medium_saturated` | `workload=pareto_medium_saturated/cache=paged-kv-cache/batch=continuous-batching/mrr=32/block=16/prefix_caching=enabled/sched=ragged-batch/budget=512/attn=flash/cudagraph_mode=full-and-piecewise/draft=Qwen_Qwen3-0.6B/spec_k=4` | `goodput` | 2.08 | 209.97 | goodput +10013.1% |
