# 性能剖析与诊断指南 (Profiling & Diagnostics Guide)

在进行 LLM 推理引擎性能优化时，仅看吞吐或端到端延迟往往无法区分 **CPU 发射开销（Overhead-Bound）**、**显存带宽受限（Memory-Bandwidth-Bound）**、**算力受限（Compute-Bound）** 与 **显存分配/碎片问题**。

本指南按「**选工具 → 抓数据 → 读指标 → 定优化方向**」的自顶向下工作流，整合项目内建剖析能力与 NVIDIA / PyTorch 生态工具（**Nsight Systems**、**PyTorch Profiler**、**Nsight Compute**、**PyTorch Memory Viz**），覆盖从系统级时间线、CUDA Graph / Piecewise 分段图重放、单 Kernel 微架构 Roofline 到显存生命周期的完整诊断闭环。

> [!IMPORTANT]
> **剖析铁律**：任何 Profiler（尤其是 PyTorch Profiler 与 `ncu`）都会显著扰动真实延迟。
> 1. **吞吐、延迟与加速比结论**必须以不开启 Profiler 的正式基准评测为准（见 [基准测试全景指南](../benchmarks/overview.md)）；
> 2. **剖析产物统一写入 `tmp/` 或 `*.local.json`**，严禁污染 `benchmarks/results/history/` 与 `benchmarks/golden/`。

---

## 一、工具选型与自顶向下诊断流程

### 1. 工具选型速查表

| 诊断层次 | 推荐工具 | 核心能力与回答的问题 | 典型适用场景 / 注意事项 |
| :--- | :--- | :--- | :--- |
| **0. 宏观基线** | `mini-infra bench`（内置 `StagedStepTimer`） | 无扰动测量 `TTFT` / `ITL` / `Makespan`、`model_ms` vs `host_submit_ms`、`MBU` / `MFU` 与显存峰值 | 每次优化前后的对照基线；先确定慢在 Prefill、Decode 还是 MIXED 步 |
| **1. 系统时间线** | **Nsight Systems (`nsys`)** | 极低扰动的 CPU 线程 + CUDA API + GPU Stream 硬件时间线；精确识别 **GPU Bubbles** 与跨步同步墙 | **分析 CUDA Graph（Full / Piecewise）、连续批处理 CPU-GPU 重叠的首选工具** |
| **2. 算子与发射归因** | **PyTorch Profiler**（`mini_infra.profiling`）+ **Perfetto / TensorBoard** | 按模块（`mi_scope::*`）与算子类别归因耗时；统计 Host 侧 `cudaLaunchKernel` / `cudaGraphLaunch` / `cudaMemcpyAsync` 次数与 Python CPU 热点 | 排查 Python 调度与算子拆解；**不可用其耗时判断 Overhead-Bound 加速比** |
| **3. 单 Kernel 微架构** | **Nsight Compute (`ncu`)** | 单 Kernel 的硬件计数器、**Speed of Light (SOL)**、**Roofline**、L1/L2 缓存、Occupancy 与 Warp Stall 原因 | 仅在 `nsys` 确认 **GPU 已打满、无空泡** 后调优手写 Triton Kernel 或 GEMM；**严禁用于评估 CUDA Graph 收益** |
| **4. 显存生命周期** | **PyTorch Memory Snapshot**（`MemorySnapshotTracker`）+ **Memory Viz** | 记录每次 CUDA 显存分配/释放的完整时间线与 Python 调用栈，按生命周期阶段导出快照 | 定位峰值激活、Allocator 碎片、physical block pool 与共享 graph pool 复用验证 |

### 2. 推荐排查路径

```mermaid
flowchart LR
    A["1. mini-infra bench<br/>定位慢在 Prefill / Decode / MIXED"] --> B["2. Nsight Systems (nsys)<br/>观察 CPU-GPU 时间线"]
    B -->|"GPU 有明显空泡<br/>host_submit_ms 占比高"| C["Overhead-Bound<br/>PyTorch Profiler LaunchProfile<br/>与 nsys CUDA API 轨定位发射热点"]
    B -->|"GPU Stream 排满<br/>无明显空泡"| D["GPU-Bound<br/>Nsight Compute (ncu)<br/>单 Kernel Roofline 与访存调优"]
    A -->|"峰值显存异常 / OOM<br/>或验证 graph pool"| E["Memory Issue<br/>MemorySnapshotTracker<br/>+ PyTorch Memory Viz"]
```

---

## 二、Nsight Systems (`nsys`)：低扰动 CPU-GPU 时间线

当你需要判断单步究竟是 **CPU 发射跟不上（Overhead-Bound）** 还是 **GPU 算满（GPU-Bound）**，或者剖析 Full Decode / Piecewise CUDA Graph（见 [CUDA Graph 架构](../architecture/cuda-graph.md)）中各段重放与图外 Attention 的重叠情况时，**优先使用 `nsys`**。

### 1. 采集命令

#### 方式 A：全局低扰动时间线（推荐起步，`--cuda-graph-trace=graph`）

将每个 CUDA Graph 视作整体事件记录，运行期扰动最低，适合直接观察 GPU 空泡、CUDA Graph 重放与图外 Attention 交替间隙：

```bash
mkdir -p tmp/nsys

nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=graph \
  --sample=none \
  --force-overwrite=true \
  -o tmp/nsys/piecewise_graph \
  mini-infra bench scheduler case \
    --tag nsys-pw \
    --caching-method paged-kv-cache \
    --batching-method continuous-batching \
    --batching-policy ragged-batch \
    --token-budget 256 \
    --attention-backend flash \
    --cudagraph-mode full-and-piecewise \
    --max-running-requests 8 \
    --prompt-lens 256 256 256 256 1024 \
    --output-budgets 16 16 16 16 8 \
    --arrival-times-ms 0 0 0 0 50 \
    --warmup 1 --repeats 1 \
    --output tmp/results/nsys_pw.local.json
```

#### 方式 B：展开 CUDA Graph 内部节点（`--cuda-graph-trace=node`）

若需查看单个 CUDA Graph 或 Piecewise 子图内部各 Kernel（如 GEMM、RMSNorm、RoPE 与 `_PiecewiseWorkspace` 段间 `copy_`）的 GPU 耗时分布，将 `--cuda-graph-trace=graph` 改为 `--cuda-graph-trace=node`：

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=node \
  --sample=none \
  --force-overwrite=true \
  -o tmp/nsys/piecewise_node \
  mini-infra bench scheduler case \
    --tag nsys-pw-node \
    --caching-method paged-kv-cache \
    --batching-method continuous-batching \
    --batching-policy ragged-batch \
    --token-budget 256 \
    --attention-backend flash \
    --cudagraph-mode piecewise \
    --max-running-requests 8 \
    --prompt-lens 256 256 256 256 1024 \
    --output-budgets 8 8 8 8 4 \
    --arrival-times-ms 0 0 0 0 50 \
    --warmup 1 --repeats 1 \
    --output tmp/results/nsys_pw_node.local.json
```

> [!NOTE]
> `--cuda-graph-trace=node` 会带来明显的运行时追踪开销，**仅用于拆解图内 GPU Kernel 占比**，请勿以该模式下的总时长评估端到端性能。

#### 方式 C：跳过加载与录制期，精准抓取稳态几步（`--capture-range=cudaProfilerApi`）

完整的 CLI 进程包含权重加载、warmup 与 `capture_model()`（约 1 秒），会导致 `.nsys-rep` 体积偏大。编写 `tmp/` 专项剖析脚本时，可在稳态目标步骤前后加上 CUDA Profiler 与 NVTX 区间控制：

```python
import torch

# 前置加载、capture_model() 与 warmup 均在区间外完成
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStart()
for step_idx in range(5):
    torch.cuda.nvtx.range_push(f"steady_step_{step_idx}")
    runner.execute_model(...)
    torch.cuda.nvtx.range_pop()
torch.cuda.synchronize()
torch.cuda.cudart().cudaProfilerStop()
```

再搭配 `--capture-range=cudaProfilerApi` 运行：

```bash
nsys profile \
  --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=graph \
  --capture-range=cudaProfilerApi \
  --capture-range-end=stop \
  --force-overwrite=true \
  -o tmp/nsys/steady_steps \
  python tmp/your_profile_script.py
```

### 2. 命令行速览与 GUI 分析

先在终端用 `nsys stats` 快速打印汇总表：

```bash
nsys stats \
  --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
  tmp/nsys/piecewise_graph.nsys-rep
```

深度排查时，将 `tmp/nsys/*.nsys-rep` 下载到本地，用 **NVIDIA Nsight Systems GUI** 打开，重点对照以下 4 个信号：

1. **上下对齐 `CUDA HW`（Stream 轨）与 `CUDA API`（Host 轨）**：
   - 若相邻 Kernel / Graph 之间 GPU Stream 存在明显空白（GPU Bubbles），且同期 CPU 正在密集执行 Python 逻辑或 `cudaLaunchKernel` / `cuLaunchKernel`，说明处于 **Overhead-Bound**；
   - 若 GPU Stream 排满而 CPU 提前落入 `cudaStreamSynchronize` 等待，说明单步已被 GPU 算满。
2. **检查 Piecewise 步的段间缝隙**：
   - 放大一个 MIXED 步，观察 `L + 1` 次 `cudaGraphLaunch` 与 `L` 次图外 Attention（`write_kv_to_paged_pool` 的 `index_copy_` + Triton `paged_flash_attention_forward`）之间的空隙长度，确认残余 CPU 开销是来自图外 `index_copy_`、Triton Python dispatch 还是 `cudaGraphLaunch`。
3. **检查段内额外拷贝（`node` 粒度）**：
   - 在 `piecewise_node.nsys-rep` 中检查 `cuda_gpu_kern_sum`，统计 `_PiecewiseWorkspace` 段间 `copy_`（`direct_copy_kernel` / `elementwise_kernel`）占整步 GPU 时间的比例。
4. **检查跨步同步墙**：
   - 拉宽视野观察连续 5–10 步，量化每步末尾 `StagedStepTimer.finish()` 的 `synchronize()` 与 `next_token.tolist()` D2H 同步带来的跨步空置时长。

---

## 三、PyTorch Profiler（`mini_infra.profiling`）：算子归因与 Launch 计数

本项目在 [`src/mini_infra/profiling/`](../../src/mini_infra/profiling/) 中封装了统一配置 `ProfilerConfig` 与生命周期抽象 `BaseProfiler` / `TorchProfiler`（支持 `delay_steps` / `max_steps` 步级窗口采样，未启用时零开销回落 `NULL_PROFILER`），适用于两类场景：**模块/算子级耗时归因** 与 **Host 侧 CUDA Runtime Launch 次数统计**。

### 1. 算子与模块耗时采集

通过 CLI 直接对推理主干或 Lockstep 压测开启剖析并导出 Chrome / TensorBoard Trace：

```bash
# 方式 A：主干 Paged Continuous Batching + Ragged Batch + CUDA Graph 在线剖析
mini-infra run \
  --caching-method paged-kv-cache \
  --batching-method continuous-batching \
  --batching-policy ragged-batch \
  --token-budget 256 \
  --attention-backend flash \
  --cudagraph-mode full-and-piecewise \
  --profile \
  --tensorboard-dir tmp/tb_paged_trace

# 方式 B：Lockstep 轻量压测采集算子归因，落盘诊断 JSON 并导出 Trace
mini-infra bench lockstep case \
  --tag debug \
  --prompt-lens 512 \
  --max-new-tokens 32 \
  --repeats 1 \
  --profiling-mode all-repeats \
  --tensorboard-dir tmp/tb_trace \
  --output tmp/profile.local.json
```

在自定义脚本中可直接调用 `profile_scope` 或步级 `ProfilerConfig`：

```python
from mini_infra.profiling import ProfilerConfig, profile_scope

# 仅导出第 3~5 步（跳过前 2 步冷启动），避免 Trace 文件过大
cfg = ProfilerConfig.for_trace("tmp/tb_window", delay_steps=2, max_steps=3)
with profile_scope(model, device=device, config=cfg) as profiler:
    for _ in range(8):
        run_one_step()
        profiler.step()

breakdown = profiler.get_latency_breakdown(top=10)
```

### 2. Host 侧 CUDA Runtime Launch 剖析（Eager vs CUDA Graph）

统计 `cudaLaunchKernel*`、`cuLaunchKernel*`、`cudaGraphLaunch`、`cudaMemcpy*` 提交次数及 Python Top CPU 事件时，需关闭 `mi_scope::*` 模块钩子（`should_install_scope_hooks=False`），避免钩子干扰 CPU 事件排行。

直接运行配套脚本 [`scripts/profiling/cuda_graph_launches.py`](../../scripts/profiling/cuda_graph_launches.py)，对比单步稳态 Decode 在不同 `cudagraph_mode` 下的提交事件数：

```bash
python scripts/profiling/cuda_graph_launches.py \
  --batch-size 4 \
  --prompt-length 256 \
  --attention-backend flash \
  --cudagraph-modes none full-decode piecewise full-and-piecewise \
  --tensorboard-dir tmp/tb_launch_trace \
  --output tmp/results/profile_cuda_graph_launches.local.json
```

> [!TIP]
> [`cuda_graph_launches.py`](../../scripts/profiling/cuda_graph_launches.py) 当前聚焦单步稳态 Decode；若要剖析 Piecewise 的主战场（**MIXED / Chunked Prefill 步**），可仿照其 `profile_single_decode_step` 构造含 `q_len > 1` 的单步输入，复用 `profile_scope(device=device, config=ProfilerConfig(should_install_scope_hooks=False))` 与 `profiler.get_launch_profile()`。

### 3. Trace 可视化（Perfetto / TensorBoard）

导出的 Trace 产物为 `*.pt.trace.json`，推荐两种查看方式：

#### 方式一：Perfetto UI（推荐，轻量流畅）

在大尺寸 Trace 或开启调用栈下加载更快、60fps 交互流畅：

1. 将远程测试机上的 `tmp/tb_trace/*.pt.trace.json` 下载到本地（VS Code / Antigravity IDE 可直接在文件树右键下载）；
2. 浏览器访问 [https://ui.perfetto.dev/](https://ui.perfetto.dev/)（或 Chrome 内打开 `chrome://tracing`）；
3. 拖入 `*.pt.trace.json`，使用 `W/A/S/D` 缩放和平移，对照 **Python / CPU 线程** 与 **CUDA Stream** 定位算子热点与空泡。

#### 方式二：TensorBoard（PyTorch Profiler 插件）

提供算子统计表格、显存折线图与 GPU 利用率汇总视图：

```bash
# 1. 在远程实例启动服务
tensorboard --logdir tmp/tb_trace --port 6006
```

随后通过任一方式将端口 `6006` 转发到本地：
- **IDE 原生端口转发（推荐）**：在 VS Code / Antigravity IDE 底部 **PORTS** 面板添加 `6006`；
- **SSH 转发**：`ssh -N -L 6006:localhost:6006 <user>@<remote_ip>`；
- **GCP 转发**：`gcloud compute ssh <instance_name> --zone=<zone> -- -N -L 6006:localhost:6006`。

本地打开 `http://localhost:6006`，在右上角切换至 **PyTorch Profiler** 插件视图即可。

---

## 四、Nsight Compute (`ncu`)：单 Kernel 微架构与 Roofline 剖析

当 `nsys` 确认 GPU 已经排满、瓶颈落在某个具体计算 Kernel（例如手写 Triton FlashAttention Kernel 或关键 GEMM）时，使用 `ncu` 深入 SM 算力、HBM 带宽、缓存与 Warp Stall 级别定位原因。

> [!WARNING]
> **切勿不加过滤地对整个推理进程运行 `ncu`，也切勿用 `ncu` 评估 CUDA Graph 收益！**
> `ncu` 为收集硬件计数器会对每个目标 Kernel 串行重放数次至数十次：整模型直接跑会极慢，且完全抹平 CPU Launch 开销差异。务必配合 `-k`（Kernel 名过滤）、`-s`（跳过预热次）与 `-c`（限制采集次数），并关闭 CUDA Graph（`--cudagraph-mode none`）。

### 1. 采集命令

本仓手写 Triton Attention Kernel 名称如下，可直接用于 `-k regex:...` 过滤：
- **Paged 主干**（[`src/mini_infra/model/attention/flash.py`](../../src/mini_infra/model/attention/flash.py)）：`_paged_flash_varlen_kernel`、`_paged_flash_decode_gqa_kernel`、`_paged_flash_decode_reduce_kernel`；
- **Dense 基线**（[`src/mini_infra/model/legacy/attention/dense_flash.py`](../../src/mini_infra/model/legacy/attention/dense_flash.py)）：`_flash_attention_forward_kernel`。

#### 方式 A：剖析主干 Paged FlashAttention Kernel（推荐）

```bash
mkdir -p tmp/ncu

# 跳过前 28 次匹配发射（避开首轮冷启动），仅采集 2 次稳态 Kernel
ncu \
  --set detailed \
  -k "regex:_paged_flash_(varlen|decode_gqa)_kernel" \
  -s 28 -c 2 \
  -f -o tmp/ncu/paged_flash_detailed \
  mini-infra run \
    --caching-method paged-kv-cache \
    --batching-method continuous-batching \
    --batching-policy ragged-batch \
    --token-budget 256 \
    --attention-backend flash \
    --cudagraph-mode none \
    --warmup 0 \
    --max-new-tokens 4
```

#### 方式 B：剖析独立 Dense Attention 微基准（最快，零模型加载）

[`scripts/benchmark/attention_kernel.py`](../../scripts/benchmark/attention_kernel.py) 默认会派生子进程，配合 `--worker` 可直接在单进程中跑指定长度，免去 `--target-processes all` 的额外开销：

```bash
ncu \
  --set detailed \
  -k "regex:_flash_attention_forward_kernel" \
  -s 2 -c 1 \
  -f -o tmp/ncu/dense_flash_L4096 \
  python scripts/benchmark/attention_kernel.py \
    --worker --backend flash --mode prefill --length 4096 --warmup 2 --repeats 1
```

#### `--set` 档位选择

| `--set` 档位 | 包含的核心 Section | 耗时与用途 |
| :--- | :--- | :--- |
| `basic` | SpeedOfLight、LaunchStats、Occupancy、WorkloadDistribution | 最快，快速确认 SM% 与 Memory% 粗略瓶颈 |
| `detailed`（日常推荐） | 在 `basic` 基础上增加 Roofline Chart、MemoryWorkloadAnalysis、ComputeWorkloadAnalysis、SourceCounters | 日常调优首选，覆盖 Roofline 与访存效率 |
| `full` | 全部 Section（含 WarpStateStats、InstructionStats、SchedulerStats 等） | 深度排查 Warp Stall 原因、指令级瓶颈与源码行热点时使用 |

> [!NOTE]
> **权限报错 `ERR_NVGPUCTRPERM` 处理**：Linux 默认可能限制非管理员读取 GPU 性能计数器。宿主机需确保内核模块参数 `NVreg_RestrictProfilingToAdminUsers=0`（参见 NVIDIA 文档），或在具备 `CAP_SYS_ADMIN` / `sudo` 权限的环境下运行 `ncu`。

### 2. 报告查看与核心指标解读

既可在终端快速预览摘要，也可下载 `tmp/ncu/*.ncu-rep` 到本地用 **NVIDIA Nsight Compute GUI** 查看图表与源码映射：

```bash
# 终端查看已落盘的 .ncu-rep 摘要
ncu --import tmp/ncu/paged_flash_detailed.ncu-rep --page details
```

重点按顺序检查以下 4 个 Section：

1. **GPU Speed of Light Throughput (SOL)**：
   - 对比 `Compute (SM) Throughput (%)` 与 `Memory Throughput (%)`：
   - **Memory% 高（> 60–70%）、Compute% 低**：典型 Memory-Bandwidth-Bound（如 Decode Attention、RMSNorm、Elementwise），优化方向是减少 HBM 读写（算子融合、GQA 头折叠、降低中间张量精度）；
   - **Compute% 高、Memory% 低**：Compute-Bound（如大 Batch Prefill GEMM / Attention），优化方向是 Tensor Core 利用率、Tile 尺寸（`BLOCK_M` / `BLOCK_N`）与流水线级数（`num_stages`）；
   - **两者双低（均 < 40%）**：通常受限于 Grid 太小（Wave Quantization / SM 吃不满，如小并发 Decode 未开 Split-KV）或严重的延迟停顿（Latency-Bound）。
2. **Roofline Chart**：
   - 观察 Kernel 落点位于斜坡区（Bandwidth-Bound）还是平台区（Compute-Bound），以及距离硬件理论屋顶线的垂直差距。
3. **Memory Workload Analysis**：
   - 检查 HBM 吞吐、L1/L2 Cache 命中率、全局访存合并度（Sector per Request，重点排查非连续访问与间接 `block_tables` 查表带来的额外事务）以及 Shared Memory Bank Conflict。
4. **Occupancy & Warp State Statistics**（`full` 档位）：
   - 对比 `Theoretical Occupancy` 与 `Achieved Occupancy`，看是否被寄存器数（Registers/Thread）或 Shared Memory 上限卡住；
   - 查看 Top Warp Stall 原因：`Long Scoreboard` 偏高意味着在等全局显存返回（可调大 `num_stages` / 提高并发度掩盖延迟），`Short Scoreboard` / `Barrier` 偏高意味着 Shared Memory 或块内同步受限。

---

## 五、PyTorch Memory Viz（`MemorySnapshotTracker`）：显存时间线与峰值归因

在 Paged KV Cache、Ragged Batch 与 CUDA Graph 交织运行时，单纯看 `peak_allocated_mb` 难以回答「峰值由谁贡献」「是否存在未释放的中间张量」「共享 graph pool 是否真正复用了显存」。本项目内置了零性能损耗的分阶段显存快照工具 [`MemorySnapshotTracker`](../../src/mini_infra/profiling/snapshot.py)。

### 1. 零侵入采集（推荐）

无需修改任何业务代码，在任意 CLI 命令前声明 `MINI_INFRA_SNAPSHOT_DIR` 即可激活（未设置时生产开销为 0）：

```bash
MINI_INFRA_SNAPSHOT_DIR=tmp/snapshots/full_and_piecewise \
  mini-infra bench scheduler case \
    --tag mem-fapw \
    --caching-method paged-kv-cache \
    --batching-method continuous-batching \
    --batching-policy ragged-batch \
    --token-budget 256 \
    --attention-backend flash \
    --cudagraph-mode full-and-piecewise \
    --max-running-requests 8 \
    --warmup 0 --repeats 1 \
    --output tmp/results/mem_fapw.local.json
```

在自定义 Python 脚本中也可使用上下文管理器显式打点：

```python
from mini_infra.profiling import MemorySnapshotTracker

with MemorySnapshotTracker("tmp/snapshots/custom", device=device) as tracker:
    run_phase_1()
    tracker.record_stage("after_phase_1")
    run_phase_2()
```

### 2. 内置生命周期快照节点

Paged 主干（[`src/mini_infra/engine/engine_core.py`](../../src/mini_infra/engine/engine_core.py)）已内置如下阶段打点（控制台实时打印当前已分配与历史峰值显存）：

| 阶段标识 | 触发时机 | 落盘产物 | 诊断重点 |
| :--- | :--- | :--- | :--- |
| `00_paged_before_pool_init` | 模型加载完成、分配 physical block pool 前 | 独立 `.pickle` | 基准模型权重常驻显存 |
| `01_paged_pool_allocated` | `PagedBlockCache` 分配完成 | 独立 `.pickle` | physical block pool 常驻显存定格点 |
| `01b_paged_cudagraph_captured` | 启用 CUDA Graph 时 `capture_model()` 完成 | 独立 `.pickle` | 验证共享 graph pool 增量、`capture_allocated_bytes`、`_PiecewiseWorkspace` 与 cuBLAS workspace |
| `02_paged_prefill_step` / `02_paged_mixed_step` / `03_paged_decode_step` | Prefill / Chunked Prefill / MIXED / Decode 步完成 | 打印实时显存（`dump=False`，完整轨迹含于 `snapshot_full.pickle`） | 观察单步激活峰值、增量执行与就地写池轨迹，避免 chunked-prefill 逐步落盘 |
| `snapshot_full.pickle` | 引擎运行结束 `stop()` 时导出 | 完整时间线 `.pickle` | 全生命周期显存波动、峰值叠加与退出回收全貌 |

### 3. 在 Memory Viz 中可视化分析

1. 将远程生成的 `tmp/snapshots/.../snapshot_full.pickle`（或某阶段独立 `.pickle`）下载到本地；
2. 浏览器打开官方可视化工具 [https://pytorch.org/memory_viz](https://pytorch.org/memory_viz)，将 `.pickle` 文件直接拖入页面；
3. 按以下 3 个视图逐层排查：
   - **Active Memory Timeline（活跃显存时间线）**：定位最高峰值柱子，点击峰值瞬时查看当时存活的所有张量块，区分模型权重、physical block pool、单步激活值（Attention / MLP / `lm_head`）是否发生时空叠加；点击任意色块，右侧即显示分配它的完整 Python 文件与行号调用栈。
   - **Allocator State History（分配器预留与碎片）**：切换至该视图对比 `Allocated` 与 `Reserved` 差距，识别 CUDA Caching Allocator 碎片或大块闲置段（Segment）。
   - **验证 CUDA Graph 共享 graph pool 与零泄漏**：
     - 对比 `01_paged_pool_allocated` 与 `01b_paged_cudagraph_captured`：健康状态下 `capture_allocated_bytes` 应接近 `0 MiB`（`weak_ref_tensor` 与 Piecewise 段返回 `None` 生效），常驻增量仅来自录制流 cuBLAS workspace（约 8 MiB）与 `_PiecewiseWorkspace`（`max_tokens=256` 约 3.6 MiB，`1024` 约 14.5 MiB）；
     - 查看时间线末尾退出阶段，确认请求退场与引擎销毁后无残留活跃张量或引用环泄漏。

---

## 六、综合诊断速查表（症状 → 指标 → 工具 → 优化方向）

| 诊断维度 | 核心观察指标 | 首选工具 | 常见根因与优化方向 |
| :--- | :--- | :--- | :--- |
| **Host 提交与空泡** | `host_submit_ms / model_ms`、GPU Bubbles、`cudaLaunchKernel` vs `cudaGraphLaunch` 次数 | `mini-infra bench` + `nsys`（`graph`）+ `cuda_graph_launches.py` | • Decode 步存在数百次 Launch：启用 `full-decode` / `full-and-piecewise`<br>• Piecewise 下图外 Attention 发射仍高：融合 `write_kv_to_paged_pool`、精简图外校验与 Triton dispatch<br>• 跨步末尾空置：演进异步调度消除每步 D2H `.tolist()` 同步 |
| **模块与算子归因** | Attention / MLP / RMSNorm 占比；GEMM vs Elementwise / Memory 搬运占比 | PyTorch Profiler + Perfetto / `nsys`（`node`） | • Attention 占比高：启用 KV Cache 与 `flash` attention backend<br>• Elementwise / `copy_` 占比高：横向/纵向算子融合（如 Fused RMSNorm、消除段间多余拷贝） |
| **单 Kernel 硬件效率** | `MBU` / `MFU`；`ncu` SOL（SM% vs Memory%）、Roofline、Occupancy、Warp Stall | `mini-infra bench` + `ncu`（`detailed` / `full`） | • Decode Memory-Bound（理想 MBU 60%~80%）：优化 GQA 头折叠、KV 访存合并与 Split-KV 切分<br>• 小并发双低：增大并行度（Split-KV / 调整 `BLOCK_M`、`BLOCK_N`、`num_stages`） |
| **显存足迹与碎片** | `peak_allocated_mb` vs `peak_reserved_mb`、`fragmentation_mb`、`capture_allocated_bytes` | `MemorySnapshotTracker` + PyTorch Memory Viz | • 长短请求混跑碎片大：启用 `paged-kv-cache`<br>• Prefill 激活峰值叠加：启用 `chunked-prefill` / `ragged-batch` 限制单步 Token 预算<br>• Graph 录制显存膨胀：复用共享 `graph_pool`、`cudagraph_capture_stream` 与 `weak_ref_tensor` |
