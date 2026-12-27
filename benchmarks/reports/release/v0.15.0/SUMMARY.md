# Release v0.15.0 — 基准评测与演进汇总报告

## 实验环境与评测口径 (Experiment Environment & Methodology)

| 维度 | 配置与实测环境 |
| :--- | :--- |
| **Target Model** | `Qwen/Qwen3-4B` · `float16` · rev `1cfa9a720891` · 4.02B (36L / 32Q / 8KV / d=128) |
| **Hardware** | NVIDIA L4 · VRAM `22.0 GiB` · Peak `300 GB/s` / `121 TFLOPS` · SM `2010 MHz` · Driver `580.196.07` |
| **Software Stack** | PyTorch `2.14.1+cu130` · CUDA `13.0` · Triton `3.8.0` · Python `3.10.12` |
| **Protocol** | `warmup=1`, `repeats=3`, 聚合口径：`median ± std` |
| **Correctness Gate** | ✅ Passed (match `100.0%`)（golden 逐 token / 首 token logits 门禁） |
| **Revision** | `73577f0` (clean) · Baseline: `baseline (fixed batching)*` (`236fe2f`) |

基准版本：`baseline (fixed batching)*` (`236fe2f`)，GPU：NVIDIA L4，数值为 median，括号内为相对同 Scale 基准的变化比（>1 表示更快/更高）。

| 版本 | Scale | commit | total_requests | prompt | max_new_tokens | Makespan (ms) | TTFT P50 (ms) | TPOT P50 (ms) | ITL P95 (ms) | 吞吐 (tok/s) | 总吞吐 (tok/s) | 峰值显存 (MiB) | 活跃 KV (MiB) | KV physical block pool (MiB) | batch slot 利用率 | 正确性 |
| :--- | :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| baseline (fixed batching)* | `small` | 236fe2f | 16 | 24..63(μ=42) | 9..31(μ=17) | 4270.14 (1.00x) | 867.48 (1.00x) | 58.82 (1.00x) | 64.20 | 65.3 (1.00x) | — | 7950 | 100.1 | 100.1 | 67.7% | ✅ |
| baseline (fixed batching)* | `medium` | 236fe2f | 32 | 64..253(μ=133) | 33..96(μ=58) | 21882.86 (1.00x) | 6179.34 (1.00x) | 58.13 (1.00x) | 67.67 | 85.5 (1.00x) | — | 8620 | 391.5 | 391.5 | 66.4% | ✅ |
| baseline (fixed batching)* | `large` | 236fe2f | 64 | 258..1017(μ=578) | 65..189(μ=117) | 147916.63 (1.00x) | 61180.02 (1.00x) | 96.37 (1.00x) | 103.21 | 50.4 (1.00x) | — | 11294 | 1355.6 | 1355.6 | 71.3% | ✅ |
| v0.4.0 (continuous batching)* | `small` | 236fe2f | 16 | 24..63(μ=42) | 9..31(μ=17) | 3515.22 (1.21x) | 111.16 (7.80x) | 79.23 (0.74x) | 128.66 | 79.4 (1.21x) | — | 7988 | 118.1 | 118.1 | 74.2% | ✅ |
| v0.4.0 (continuous batching)* | `medium` | 236fe2f | 32 | 64..253(μ=133) | 33..96(μ=58) | 17749.77 (1.23x) | 4414.36 (1.40x) | 65.71 (0.88x) | 119.05 | 105.4 (1.23x) | — | 8955 | 578.2 | 578.2 | 88.2% | ✅ |
| v0.4.0 (continuous batching)* | `large` | 236fe2f | 64 | 258..1017(μ=578) | 65..189(μ=117) | 127777.28 (1.16x) | 48222.32 (1.27x) | 129.54 (0.74x) | 186.86 | 58.4 (1.16x) | — | 12214 | 2120.6 | 2120.6 | 94.9% | ✅ |
| v0.5.0 (paged kv cache)* | `small` | 236fe2f | 16 | 24..63(μ=42) | 9..31(μ=17) | 3448.13 (1.24x) | 103.33 (8.40x) | 76.99 (0.76x) | 126.09 | 80.9 (1.24x) | — | 7847 | 76.5 | 94.5 | 100.0% | ✅ |
| v0.5.0 (paged kv cache)* | `medium` | 236fe2f | 32 | 64..253(μ=133) | 33..96(μ=58) | 17773.36 (1.23x) | 4452.97 (1.39x) | 67.43 (0.86x) | 124.04 | 105.2 (1.23x) | — | 8259 | 227.2 | 310.5 | 100.0% | ✅ |
| v0.5.0 (paged kv cache)* | `large` | 236fe2f | 64 | 258..1017(μ=578) | 65..189(μ=117) | 105475.63 (1.40x) | 45915.01 (1.33x) | 108.70 (0.89x) | 182.24 | 70.7 (1.40x) | — | 10973 | 900.0 | 1226.2 | 100.0% | ✅ |
| v0.6.0 (token budget)* | `small` | 236fe2f | 16 | 24..63(μ=42) | 9..31(μ=17) | 3530.80 (1.21x) | 179.76 (4.83x) | 78.20 (0.75x) | 128.24 | 79.0 (1.21x) | — | 7847 | 74.2 | 94.5 | 100.0% | ✅ |
| v0.6.0 (token budget)* | `medium` | 236fe2f | 32 | 64..253(μ=133) | 33..96(μ=58) | 17405.68 (1.26x) | 4411.92 (1.40x) | 66.35 (0.88x) | 123.47 | 107.4 (1.26x) | — | 8096 | 227.2 | 310.5 | 100.0% | ✅ |
| v0.6.0 (token budget)* | `large` | 236fe2f | 64 | 258..1017(μ=578) | 65..189(μ=117) | 105450.11 (1.40x) | 45969.35 (1.33x) | 108.91 (0.88x) | 187.67 | 70.8 (1.40x) | — | 9340 | 861.8 | 1226.2 | 100.0% | ✅ |
| v0.7.0 (chunked prefill)* | `small` | 236fe2f | 16 | 24..63(μ=42) | 9..31(μ=17) | 3463.64 (1.23x) | 176.85 (4.91x) | 76.83 (0.77x) | 127.53 | 80.6 (1.23x) | — | 7847 | 74.2 | 94.5 | 100.0% | ✅ |
| v0.7.0 (chunked prefill)* | `medium` | 236fe2f | 32 | 64..253(μ=133) | 33..96(μ=58) | 17968.06 (1.22x) | 4612.96 (1.34x) | 68.34 (0.85x) | 125.71 | 104.1 (1.22x) | — | 8111 | 227.2 | 310.5 | 99.2% | ✅ |
| v0.7.0 (chunked prefill)* | `large` | 236fe2f | 64 | 258..1017(μ=578) | 65..189(μ=117) | 105111.85 (1.41x) | 45558.08 (1.34x) | 108.39 (0.89x) | 206.83 | 71.0 (1.41x) | — | 9219 | 861.8 | 1226.2 | 98.8% | ✅ |
| v0.8.0 (prefix caching)* | `small` | 236fe2f | 16 | 24..63(μ=42) | 9..31(μ=17) | 3421.59 (1.25x) | 158.92 (5.46x) | 75.98 (0.77x) | 124.16 | 81.5 (1.25x) | — | 7847 | 74.2 | 94.5 | 100.0% | ✅ |
| v0.8.0 (prefix caching)* | `medium` | 236fe2f | 32 | 64..253(μ=133) | 33..96(μ=58) | 18118.52 (1.21x) | 4657.92 (1.33x) | 69.10 (0.84x) | 128.36 | 103.2 (1.21x) | — | 8111 | 227.2 | 310.5 | 99.2% | ✅ |
| v0.8.0 (prefix caching)* | `large` | 236fe2f | 64 | 258..1017(μ=578) | 65..189(μ=117) | 105146.86 (1.41x) | 45583.94 (1.34x) | 108.34 (0.89x) | 206.12 | 71.0 (1.41x) | — | 9219 | 861.8 | 1226.2 | 98.8% | ✅ |
| v0.10.0 (flash + varlen attention)* | `small` | 236fe2f | 16 | 24..63(μ=42) | 9..31(μ=17) | 2831.82 (1.51x) | 137.62 (6.30x) | 60.96 (0.96x) | 103.30 | 98.5 (1.51x) | — | 7842 | 72.0 | 94.5 | 100.0% | ✅ |
| v0.10.0 (flash + varlen attention)* | `medium` | 236fe2f | 32 | 64..253(μ=133) | 33..96(μ=58) | 15325.38 (1.43x) | 3836.21 (1.61x) | 58.26 (1.00x) | 104.48 | 122.0 (1.43x) | — | 8086 | 227.2 | 310.5 | 99.2% | ✅ |
| v0.10.0 (flash + varlen attention)* | `large` | 236fe2f | 64 | 258..1017(μ=578) | 65..189(μ=117) | 59900.25 (2.47x) | 24655.68 (2.48x) | 59.42 (1.62x) | 134.40 | 124.6 (2.47x) | — | 9071 | 861.8 | 1226.2 | 98.8% | ✅ |
| v0.11.0 (ragged batch)* | `small` | 236fe2f | 16 | 24..63(μ=42) | 9..31(μ=17) | 2628.82 (1.62x) | 109.97 (7.89x) | 53.86 (1.09x) | 62.97 | 106.1 (1.62x) | — | 7842 | 72.0 | 94.5 | 100.0% | ✅ |
| v0.11.0 (ragged batch)* | `medium` | 236fe2f | 32 | 64..253(μ=133) | 33..96(μ=58) | 14534.53 (1.51x) | 3415.81 (1.81x) | 54.61 (1.06x) | 66.09 | 128.7 (1.51x) | — | 8086 | 227.2 | 310.5 | 99.9% | ✅ |
| v0.11.0 (ragged batch)* | `large` | 236fe2f | 64 | 258..1017(μ=578) | 65..189(μ=117) | 56812.96 (2.60x) | 23063.05 (2.65x) | 56.37 (1.71x) | 99.59 | 131.3 (2.60x) | — | 9071 | 861.8 | 1226.2 | 99.4% | ✅ |
| v0.12.0 (cuda graph)* | `small` | 236fe2f | 16 | 24..63(μ=42) | 9..31(μ=17) | 1958.31 (2.18x) | 109.79 (7.90x) | 41.00 (1.43x) | 56.62 | 142.5 (2.18x) | — | 7850 | 72.0 | 94.5 | 100.0% | ✅ |
| v0.12.0 (cuda graph)* | `medium` | 236fe2f | 32 | 64..253(μ=133) | 33..96(μ=58) | 10662.53 (2.05x) | 2412.26 (2.56x) | 40.10 (1.45x) | 58.62 | 175.4 (2.05x) | — | 8094 | 227.2 | 310.5 | 99.9% | ✅ |
| v0.12.0 (cuda graph)* | `large` | 236fe2f | 64 | 258..1017(μ=578) | 65..189(μ=117) | 45319.02 (3.26x) | 18448.62 (3.32x) | 45.00 (2.14x) | 103.89 | 164.7 (3.26x) | — | 9079 | 861.8 | 1226.2 | 99.4% | ✅ |
| v0.14.0 (piecewise cuda graph) | `small` | 73577f0 | 16 | 24..63(μ=42) | 9..31(μ=17) | 1889.18 (2.26x) | 86.73 (10.00x) | 38.71 (1.52x) | 44.53 | 147.7 (2.26x) | 500.2 | 7854 | 72.0 | 94.5 | 100.0% | ✅ |
| v0.14.0 (piecewise cuda graph) | `medium` | 73577f0 | 32 | 64..253(μ=133) | 33..96(μ=58) | 10605.60 (2.06x) | 2411.50 (2.56x) | 39.72 (1.46x) | 48.77 | 176.3 (2.06x) | 576.9 | 8069 | 227.2 | 310.5 | 100.0% | ✅ |
| v0.14.0 (piecewise cuda graph) | `large` | 73577f0 | 64 | 258..1017(μ=578) | 65..189(μ=117) | 45887.04 (3.22x) | 18772.77 (3.26x) | 45.40 (2.12x) | 107.55 | 162.6 (3.22x) | 968.6 | 9054 | 861.8 | 1226.2 | 100.0% | ✅ |
| v0.15.0 (speculative decoding) | `small` | 73577f0 | 16 | 24..63(μ=42) | 9..31(μ=17) | 1471.63 (2.90x) | 150.41 (5.77x) | 25.85 (2.28x) | 83.64 | 189.6 (2.90x) | 642.1 | 9080 | 152.0 | 168.0 | 100.0% | ✅ |
| v0.15.0 (speculative decoding) | `medium` | 73577f0 | 32 | 64..253(μ=133) | 33..96(μ=58) | 8344.82 (2.62x) | 1374.52 (4.50x) | 27.06 (2.15x) | 96.17 | 224.1 (2.62x) | 733.1 | 9466 | 424.0 | 552.0 | 100.0% | ✅ |
| v0.15.0 (speculative decoding) | `large` | 73577f0 | 64 | 258..1017(μ=578) | 65..189(μ=117) | 36476.36 (4.06x) | 15638.51 (3.91x) | 34.91 (2.76x) | 169.22 | 204.6 (4.06x) | 1218.5 | 11201 | 1532.0 | 2180.0 | 100.0% | ✅ |

## 一、跨版本演化与扩展趋势 (Evolution & Scaling Across Releases)

![Evolution & Scaling](./evolution/scheduler/evolution_and_scaling.png)

## 二、在线服务压力扫描摘要 (Serving Load & SLO Benchmarks)

| 评测场景 | 负载模型 | Peak Output (tok/s) | Peak Total (tok/s) | Best Interactivity (tok/s/user) | Peak Goodput (tok/s) | Max Load @ ≥90% SLO | Max Load @ ≥99% SLO | Peak Decode MBU | Peak VRAM |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| 并发扩展与 Pareto 前沿 | Closed-Loop (mrr) | 440.6 (`mrr=32`) | 1595.6 | 48.7 (`mrr=1`) | 199.8 (`mrr=32`) | — | — | 72.4% | 10.48 GiB (48%) |
| 在线到达率压测与 SLO | Open-Loop (Poisson QPS) | 353.3 (`64.3 QPS`) | 1181.4 | 39.3 (`3.3 QPS`) | 295.4 (`6.6 QPS`) | `6.6 QPS` (300.9 tok/s) | — | 68.5% | 9.72 GiB (44%) |

### 1. 并发扩展与 Pareto 前沿 (Concurrency Scaling & Pareto Frontier)

- 套件规范：`concurrency-pareto-serving` · SLO 约束口径：TTFT ≤ `1000 ms` · TPOT ≤ `50 ms/tok` (≥ `20.0 tok/s/user`) · [完整扫描点明细报告](./serving/concurrency-pareto-serving/REPORT.md)

![Concurrency Pareto & Interactivity](./serving/concurrency-pareto-serving/pareto_and_interactivity.png)

### 2. 在线到达率压测与 SLO (Online Serving Load Sweep & SLO)

- 套件规范：`arrival-rate-slo-sweep` · SLO 约束口径：TTFT ≤ `1000 ms` · TPOT ≤ `50 ms/tok` (≥ `20.0 tok/s/user`) · [完整扫描点明细报告](./serving/arrival-rate-slo-sweep/REPORT.md)

![Online Serving Load Sweep & SLO](./serving/arrival-rate-slo-sweep/qps_load_sweep_and_slo.png)

## 三、白盒执行剖析与优化指引 (White-Box Execution Anatomy & Next Steps)

![White-Box Execution Anatomy](./profiling/scheduler/profiling_and_optimization.png)

基于当前调度器版本 `v0.15.0 (speculative decoding)`（`requests=32, max_running=8`）下的基准测量与轨迹剖析，诊断如下：

### 1. batch slot 与并发容量利用率诊断（调度效率）
- 🔹 **执行 batch slot 有效率（Slot Utilization）为 100.0%**，**并发容量利用率（Running Capacity Utilization）为 84.2%**，**Prompt Padding 有效率为 100.0%**。
- 🔹 **硬件屋顶线利用率**：Prefill MFU `23.2%`，Decode MBU `66.1%`（Target 纯模型口径），Decode MFU `4.82%`。

### 2. 请求排队与尾延迟诊断（P50 / P95 / P99）
- 🔹 **排队延迟**：P50 = `1286.3 ms`，P95 = `3377.6 ms`，P99 = `3488.4 ms`；**Prefill 延迟**：P50 = `109.6 ms`，P95 = `299.5 ms`，P99 = `343.3 ms`；**TTFT**：P50 = `1374.5 ms`，P95 = `3493.8 ms`，P99 = `3612.8 ms`。
- 🔹 **请求级每 Token 解码延迟（TPOT）**：P50 = `27.06 ms`，P95 = `35.86 ms`，P99 = `38.72 ms`。
- 🔹 **相邻 Token 步间延迟（ITL）**：P50 = `0.00 ms`，P95 = `96.17 ms`，P99 = `130.99 ms`，Max = `175.00 ms`。
- 🔹 **迭代调度步数**：Prefill `1` 步 / Decode `76` 步 / Mixed `22` 步，最长连续 Prefill `1` 步，oversize prefill `0` 次。
- 🔹 **Prefill 步规模**：共 `34` 个 Prompt chunk，单步最大 padded token `512`，最长 Prefill 步 `175.00 ms`（在途 Decode 的阻塞上界）。
- 🔹 **Speculative Decoding（k=4）**：TPOT P50 = `27.06 ms`，草稿接受率 `52.5%`，平均单轮有效产出 `3.04` Token，Draft 前向耗时 `3643.92 ms`（Draft `388` 步 / Target 验证 `98` 步），Draft/Target 单步比 `c=0.20`（Draft `9.4 ms` / Target `47.0 ms`），Draft Prep `66.6 ms`。
- 🔹 **Prefix Caching**：Token 命中率 `0.0%`（`0/12744`）（独立 Prompt 负载无共享前缀），physical block 复用率 `70.2%`，惰性淘汰 `795` 个 cached block。
- 🔹 **CUDA Graph（`full-and-piecewise`）**：录制耗时 `1719.0 ms`，Full Decode `4` 桶 + Piecewise `27` 桶 × `37` 段，静态缓冲与工作区 `12.8 MiB`，Decode Host Submit `6.67 ms` / Mixed Host Submit `6.98 ms`，步级分派：Full `0` (0%) / Piecewise `99` (100%) / Eager `0` (0%)。

### 3. 显存足迹与 KV Cache 管理诊断
- 🔹 **峰值活跃 KV Cache 为 424.0 MiB**，动态显存峰值增量为 **595.0 MiB**，Allocator 预留碎片为 **107.6 MiB**，Cache 搬移开销占比为 **1.12%**，physical block 内部槽位利用率（Block Fill）为 **93.4%**。
- 👉 **下一步核心演进方向**：引入 **CUDA Graph（捕获 Draft 单步提议与 Target 分桶验证步以压低每轮 Launch 墙）**、**异步调度流水线（消除每步验证后的 D2H 同步）** 与 **轻量级 Draft Head（如 EAGLE / Medusa）或动态调整 Draft Length**，进一步降低验证轮开销并提升有效加速比。

