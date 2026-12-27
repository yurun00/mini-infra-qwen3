# Qwen/Qwen3-4B — 在线到达率压测与 SLO 多系列对比报告 (Online Serving Load Sweep & SLO Comparison)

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
| `v0.14.0` | 270.7 (`26.3 QPS`) | 905.1 | 25.0 (`3.3 QPS`) | 248.5 (`6.6 QPS`) | `6.6 QPS` (248.5 tok/s) | `6.6 QPS` (248.5 tok/s) | 71.9% | 8.14 GiB (37%) |
| `v0.15.0` | 353.3 (`64.3 QPS`) | 1181.4 | 39.3 (`3.3 QPS`) | 295.4 (`6.6 QPS`) | `6.6 QPS` (300.9 tok/s) | — | 68.5% | 9.72 GiB (44%) |

## 二、多系列到达率饱和拐点与 SLO Goodput 对比 (Online Serving Load Sweep & SLO Comparison)

![Online Serving Load Sweep & SLO Comparison](./qps_slo_comparison.png)

## 三、多系列交互速度与硬件效率对比 (User Interactivity & Hardware Efficiency Comparison)

![User Interactivity & Hardware Efficiency Comparison](./qps_interactivity_and_efficiency_comparison.png)

## 四、全扫描点详细测量数据 (Operating Points)

| 系列 | Offered QPS | Output (tok/s) | Total (tok/s) | Interactivity (tok/s/u) | TTFT P50/P95/P99 (ms) | TPOT P50/P95/P99 (ms) | ITL P95/P99/Max (ms) | E2E P50/P95/P99 (ms) | SLO Att. | Goodput (tok/s) | Decode MBU | VRAM (GiB) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `v0.14.0` | `3.3 QPS` | 160.8 | 537.6 | 25.0 | 77.7 / 166.4 / 166.4 | 40.0 / 42.7 / 42.9 | 54.1 / 64.1 / 78.7 | 2219 / 3791 / 3837 | 100.0% | 160.8 | 71.9% | 8.14 |
| `v0.14.0` | `6.6 QPS` | 248.5 | 830.9 | 23.3 | 92.3 / 284.8 / 340.0 | 42.9 / 45.0 / 45.2 | 61.7 / 69.5 / 78.0 | 2379 / 4034 / 4043 | 100.0% | 248.5 | 71.8% | 8.14 |
| `v0.14.0` | `13.2 QPS` | 270.2 | 903.6 | 23.4 | 178.3 / 2014.4 / 2018.4 | 42.7 / 45.9 / 46.1 | 61.3 / 91.6 / 92.8 | 3426 / 4382 / 4970 | 50.0% | 146.4 | 71.7% | 8.14 |
| `v0.14.0` | `26.3 QPS` | 270.7 | 905.1 | 23.6 | 310.5 / 2879.5 / 2990.7 | 42.3 / 46.3 / 46.4 | 61.3 / 114.5 / 119.4 | 3788 / 5083 / 5933 | 50.0% | 146.7 | 71.7% | 8.14 |
| `v0.14.0` | `64.3 QPS` | 270.3 | 904.0 | 23.5 | 456.7 / 3562.6 / 3614.5 | 42.5 / 46.3 / 46.3 | 61.0 / 108.3 / 121.8 | 3906 / 5788 / 6519 | 50.0% | 146.5 | 71.7% | 8.14 |
| `v0.15.0` | `3.3 QPS` | 169.8 | 567.9 | 39.3 | 150.3 / 261.7 / 261.7 | 25.4 / 41.3 / 53.0 | 97.2 / 118.2 / 127.2 | 1575 / 2727 / 2967 | 96.9% | 166.7 | 68.5% | 9.71 |
| `v0.15.0` | `6.6 QPS` | 300.9 | 1006.3 | 34.6 | 167.1 / 291.5 / 304.3 | 28.9 / 46.5 / 64.1 | 112.8 / 157.1 / 161.4 | 1866 / 3202 / 3524 | 96.9% | 295.4 | 65.1% | 9.71 |
| `v0.15.0` | `13.2 QPS` | 345.2 | 1154.4 | 33.3 | 394.2 / 1422.8 / 1429.4 | 30.1 / 49.4 / 64.4 | 112.2 / 164.6 / 173.9 | 2528 / 3465 / 3740 | 68.8% | 251.8 | 64.7% | 9.72 |
| `v0.15.0` | `26.3 QPS` | 352.2 | 1177.7 | 33.3 | 560.1 / 2347.2 / 2381.7 | 30.0 / 49.2 / 67.3 | 116.7 / 167.3 / 170.9 | 3044 / 3863 / 4333 | 50.0% | 190.9 | 64.5% | 9.72 |
| `v0.15.0` | `64.3 QPS` | 353.3 | 1181.4 | 33.4 | 735.1 / 2964.0 / 3005.1 | 29.9 / 48.9 / 67.3 | 116.1 / 165.2 / 169.8 | 3380 / 4492 / 4894 | 50.0% | 191.5 | 64.5% | 9.72 |
