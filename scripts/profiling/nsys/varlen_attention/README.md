# [Perf] Analysis: Nsight Systems Timeline, Memory, and Decode Launch Wall Breakdown for Paged Varlen FlashAttention vs. Paged Eager / Dense Flash

> **Source Issue**: https://github.com/yurun00/mini-infra-qwen3/issues/30  
> **Directory Layout**:
> - [`capture.py`](./capture.py) — Reproducible Nsight Systems capture & stats script (`--dry-run` / `--stats-only` supported)
> - [`assets/`](./assets/) — Nsight Systems GUI timeline screenshots (`paged_flash.png`, `paged_eager.png`, `dense_flash.png`)
> - [`results/`](./results/) — Terminal `nsys stats` summary tables ([`paged_flash.stats.txt`](./results/paged_flash.stats.txt), [`paged_eager.stats.txt`](./results/paged_eager.stats.txt), [`dense_flash.stats.txt`](./results/dense_flash.stats.txt)); local binary `.nsys-rep` captures also reside here (ignored by `.gitignore`)

---

## 📌 Problem Description

### 1. Observation & Context
Following end-to-end benchmarking of Paged Varlen execution and Triton `PagedFlashAttentionBackend` (tracking #27), the heavily length-skewed workload `varlen_prefill_skew` (`1x2048 + 7x64, output_budget=8, max_running_requests=8`) revealed order-of-magnitude latency and VRAM divergence across the three paths on NVIDIA L4 alongside a counter-intuitive convergence during Decode:

- **Massive Prefill divergence**: `paged+flash` takes only **~92 ms**—**~24.3x** faster than `paged+eager` (~2242 ms) and still **~10.3x** faster than `dense+flash` (~1020 ms) even though both use Triton FlashAttention.
- **Massive Peak VRAM divergence**: `paged+flash` stays flat at **~1.49 GiB**, whereas `paged+eager` spikes to **~6.79 GiB** and `dense+flash` climbs highest of all to **~7.59 GiB**.
- **Unexpected Decode convergence**: Despite `paged+flash` eliminating 84.6% of redundant KV reads, both `paged+flash` and `dense+flash` stall at **~41 ms/step** during Decode (with only `paged+eager` slower at ~60 ms/step).

This report uses **NVIDIA Nsight Systems** to dissect GPU kernel streams, host CUDA API launches, and VRAM timelines across all three paths, pinpointing each speedup mechanism and the next primary bottleneck.

### 2. Analysis Scope & Targets
- **Affected Modules & Layers** *(at capture commit `9bae939`)*:
  - **Data Plane (Worker)**: `worker/paged_runner.py` (`PagedRunner` single-H2D varlen packing), `worker/paged_block_cache.py` (`PagedBlockCache` `physical block pool`), `worker/legacy/slot_runner.py` / `dense_slot_cache.py` (`DenseSlotCache`);
  - **Compute Plane (Model)**: `model/qwen3.py` (`Qwen3ForCausalLM.forward` vs. `forward_paged` `lm_head` scope and in-place layer pool writes), `model/attention/paged_flash.py` (`_paged_flash_varlen_kernel` / `_paged_flash_decode_gqa_kernel`), `model/attention/paged_eager.py` (per-layer gather + explicit score/softmax), `model/attention/dense_flash.py` (`_flash_attention_forward_kernel`).
- **Expected Bottlenecks**:
  - [x] **Compute & Memory-Bandwidth Bound (Prefill)**: Left-padding compute bloat, full-sequence `lm_head` vocabulary projection, per-layer `block table` gathers, and $O(B \cdot H \cdot Q_{\max} \cdot K_{\max})$ score/softmax materialization;
  - [x] **Host Launch Overhead-Bound (Decode)**: Per-layer Python / `cudaLaunchKernel` overhead dominating GPU idle bubbles on a small (`0.6B`) model.

---

## 🖥️ Environment & Workload

### Hardware & Software
- **Model**: `Qwen/Qwen3-0.6B` (`28` layers, `H_q = 16`, `H_kv = 8`, `head_dim = 128`, `vocab_size = 151,936`)
- **Revision**: `c1899de289a04d12100db370d81485cdf75e47ca`
- **Precision / Dtype**: `torch.bfloat16`
- **GPU**: NVIDIA L4 (22.03 GiB usable VRAM, Compute Capability 8.9, SM Clock 2040 MHz)
- **CPU**: Intel(R) Xeon(R) CPU @ 2.20GHz
- **CUDA / Driver**: CUDA 13.0 / Driver 580.178.04
- **PyTorch / Triton**: PyTorch `2.14.1+cu130` / Triton `3.8.0` (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)
- **Profiling Tools**: NVIDIA Nsight Systems CLI `2025.1.3` (capture) + Nsight Systems GUI `2026.6.1` (visualization)

### Workload Settings
- **Batching Method**: `continuous-batching` (`max_running_requests = 8`, `batching_policy = prefill-first`)
- **Contrast Paths**:
  1. `paged+flash`: `paged-kv-cache (block_size=16)` + `attention_backend=flash`
  2. `paged+eager`: `paged-kv-cache (block_size=16)` + `attention_backend=eager`
  3. `dense+flash`: `dense-kv-cache` + `attention_backend=flash`
- **Workload (`varlen_prefill_skew`)**: 8 simultaneous requests at `t = 0 ms`—`1x2048` long prompt + `7x64` short prompts (`2,496` real tokens; `8x2048 = 16,384` left-padded rectangular tokens, **6.56x** bloat), uniform `output_budget = 8` (1 Prefill + 7 Decode steps), `warmup = 1, repeats = 1`.

### Reproduction Commands

> Note: On restricted containers / GCP VMs with `perf_event_paranoid = 4` (non-root), capture passes `--sample=none --cpuctxsw=none` to disable privileged kernel CPU sampling while keeping unprivileged CUDA / NVTX / OS Runtime and memory traces.

#### Via Script (`capture.py`)

```bash
# Dry-run: inspect all commands without requiring GPU or nsys
python scripts/profiling/nsys/varlen_attention/capture.py --dry-run

# Capture all three paths and export nsys stats tables into tmp/nsys/
python scripts/profiling/nsys/varlen_attention/capture.py --output-dir tmp/nsys

# Re-export nsys stats only from existing .nsys-rep captures
python scripts/profiling/nsys/varlen_attention/capture.py \
  --stats-only \
  --output-dir scripts/profiling/nsys/varlen_attention/results
```

#### Raw CLI Commands (Original Issue #30)

```bash
mkdir -p tmp/nsys

# 1. Capture Paged Flash (Varlen Prefill + Paged Decode)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nsys profile -o tmp/nsys/paged_flash --force-overwrite=true \
  --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-memory-usage=true \
  .venv/bin/mini-infra bench scheduler case --tag nsys \
  --caching-method paged-kv-cache --batching-method continuous-batching \
  --attention-backend flash --max-running-requests 8 \
  --prompt-lens 2048 64 64 64 64 64 64 64 --output-budget 8 --warmup 1 --repeats 1

# 2. Capture Paged Eager (same workload with --attention-backend eager)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nsys profile -o tmp/nsys/paged_eager --force-overwrite=true \
  --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-memory-usage=true \
  .venv/bin/mini-infra bench scheduler case --tag nsys \
  --caching-method paged-kv-cache --batching-method continuous-batching \
  --attention-backend eager --max-running-requests 8 \
  --prompt-lens 2048 64 64 64 64 64 64 64 --output-budget 8 --warmup 1 --repeats 1

# 3. Capture Dense Flash (same workload with --caching-method dense-kv-cache --attention-backend flash)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nsys profile -o tmp/nsys/dense_flash --force-overwrite=true \
  --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-memory-usage=true \
  .venv/bin/mini-infra bench scheduler case --tag nsys \
  --caching-method dense-kv-cache --batching-method continuous-batching \
  --attention-backend flash --max-running-requests 8 \
  --prompt-lens 2048 64 64 64 64 64 64 64 --output-budget 8 --warmup 1 --repeats 1

# 4. Terminal summary tables (kernel time / CUDA API calls / memory copies)
for name in paged_flash paged_eager dense_flash; do
  echo "=== ${name} ==="
  nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum \
    "tmp/nsys/${name}.nsys-rep"
done
```

---

## 🔬 Analysis Methodology

1. **Isolate the Measured Iteration**: In Nsight Systems GUI, skip startup, weight H2D loading, Golden verification, and Warmup (including Triton JIT), focusing on the rightmost Measure iteration (1 Prefill + 7 Decode steps, delimited by green `CUDA Event` markers).
2. **Four-Track Correlated Inspection**:
   - **`CUDA HW -> Memory Usage (no context)`**: Inspect VRAM shapes (flat resident vs. sharp spike vs. two-step jump);
   - **`CUDA HW -> Kernels`**: Inspect operator-group shares and per-layer column widths to locate true compute/bandwidth hotspots;
   - **`Main Thread -> CUDA API`**: Inspect `cudaDeviceSynchronize` stall durations (distinguishing GPU-bound from Host-bound);
   - **`Stats System View -> CUDA API Summary`**: Quantify `cudaLaunchKernel` call counts and cumulative host launch time.

---

## 📊 Results & Findings

### 1. Nsight Systems Core Comparison Table Across All Three Paths

Full terminal `nsys stats` tables are archived in [`results/paged_flash.stats.txt`](./results/paged_flash.stats.txt), [`results/paged_eager.stats.txt`](./results/paged_eager.stats.txt), and [`results/dense_flash.stats.txt`](./results/dense_flash.stats.txt).

| Observation Dimension | `paged+flash` | `paged+eager` | `dense+flash` |
|---|---|---|---|
| **Measure Prefill Span** | **~95 ms** (compact solid block) | ~2230 ms (28 thick ~80 ms columns) | ~1000 ms (28 columns + trailing ~120 ms giant block) |
| **Measure Decode Span (7 steps)** | **~290 ms** (~41 ms/step, very sparse) | ~420 ms (~60 ms/step, dense) | ~290 ms (~41 ms/step, sparse) |
| **End-of-Prefill `cudaDeviceSynchronize` Stall** | **~35 ms** | ~1100 ms (heavily GPU-bound) | ~700 ms (heavily GPU-bound) |
| **`Memory Usage (no context)` Watermark** | **0 ~ 1.49 GiB (flat throughout)** | 0 ~ 6.79 GiB (+5.3 GiB Prefill spike) | **0 ~ 7.59 GiB** (two-step surge, highest of all 3) |
| **GPU Kernel Share Breakdown (Full Process)** | `72.3% Kernels`; `_paged_flash_varlen` only **6.9%**, `_paged_flash_decode` only **6.8%**, `ampere_bf16` GEMM **12.1%** | `96.1% Kernels`; non-GEMM elementwise/Softmax (`vectorized_elementwise` 24.5% + `softmax_warp_forward` 19.0% + `elementwise` 18.4% + `unrolled_elementwise` 14.2%) consumes **76.1%**, GEMM only **6.4%** | `92.1% Kernels`; `vectorized_elementwise` 19.2% + `elementwise` 17.0% + `Kernel2` (incl. trailing `void cutlass`) **16.1%** + `_flash_attention_forward` **13.7%** + `ampere_bf16` 10.2% |

---

### 2. Nsight Systems Timeline Visual Evidence

#### Observation A: `paged_flash.nsys-rep` — Flat 1.49 GiB VRAM, Narrow Varlen Prefill & Decode Launch Wall

![paged_flash Nsight Systems timeline](./assets/paged_flash.png)

- **Memory Track (`0 to 1.49 GiB`)**: Completely flat green band across the entire Measure run with zero Prefill activation spike or transient KV duplication.
- **Prefill (`15.22s ~ 15.32s`, ~95 ms)**: All 28 layers of `_paged_flash_varlen_kernel` compress into 28 razor-thin blue needles (**6.9%** share) tight against `ampere_bf16` GEMMs (**12.1%**), with end-of-Prefill `cudaDeviceSynchronize` lasting only ~35 ms.
- **Decode (`15.32s ~ 15.69s`, 7 steps) & `CUDA API Summary`**: Kernel track density collapses upon entering Decode, leaving wide GPU idle gaps; the bottom summary confirms **`cudaLaunchKernel` consumes `50.5%` of total CUDA API time (`661.548 ms` across `73,844` calls, avg `8.958 us/call`)**, proving small-model Decode is firmly **Host Launch Overhead-Bound**.

#### Observation B: `paged_eager.nsys-rep` — 76.1% Non-GEMM Memory/Softmax Saturation & 6.79 GiB Spike

![paged_eager Nsight Systems timeline](./assets/paged_eager.png)

- **Memory Track (`0 to 6.79 GiB`)**: At `15.85s`, VRAM rockets from ~1.5 GiB to `6.79 GiB` (+5.3 GiB) due to `PagedEagerAttentionBackend` (`model/attention/paged_eager.py`) per-layer gathering `[8, 8, 2048, 128]` K/V via `block_tables`, padding queries to `[8, 16, 2048, 128]`, and materializing `[8, 16, 2048, 2048]` score and `float32` Softmax matrices.
- **Kernel Profile & CPU Stall**: 28 layers stretch into 28 thick ~80 ms pillars where `vectorized_elementwise` (24.5%) + `softmax_warp_forward` (19.0%) + `elementwise` (18.4%) + `unrolled_elementwise` (14.2%) devour **76.1%** of GPU time while `ampere_bf16` GEMM is only **6.4%**, stalling the CPU in `cudaDeviceSynchronize` for **~1.1 s**.
- **Decode (`18.08s ~ 18.55s`)**: The 7 Decode steps remain densely blue (~60 ms/step), visually exposing the ongoing 28-layer block-gather cost vs. Observation A.

#### Observation C: `dense_flash.nsys-rep` — 6.56x Full-Stack Padding Bloat & Trailing ~120 ms / 4.64 GiB Giant `lm_head`

![dense_flash Nsight Systems timeline](./assets/dense_flash.png)

- **Full-Stack Left-Padding Bloat (`16.05s ~ 16.90s`)**: Despite using `_flash_attention_forward` (13.7%), left-padding `1x2048 + 7x64` into `[8, 2048] = 16,384` tokens (6.56x) widens all 28 layers of Q/K/V/O projections, RMSNorm, RoPE, SwiGLU MLP, and FlashAttention, creating a **~0.7 s** `cudaDeviceSynchronize` stall.
- **Hidden Hotspot — Trailing ~120 ms Standalone `void cutlass...` & Vertical 7.59 GiB VRAM Jump**:
  - Right after the 28 Decoder layers (`16.92s ~ 17.03s`), `Kernel2` shows a single **~120 ms** blue `void cutlass...` GEMM—**one single operator taking longer than `paged+flash`'s entire 28-layer Prefill + `lm_head` (~95 ms)**.
  - Simultaneously at `16.33s`, VRAM jumps vertically to **`7.59 GiB`** (even higher than `paged+eager`'s `6.79 GiB`).
  - **Source-Code Attribution**: `Qwen3ForCausalLM.forward` (`src/mini_infra/model/qwen3.py:636` at commit `9bae939`) runs `return self.lm_head(hidden_states), present_key_values` on **all `16,384` positions (including 13,888 padding positions)** into the `151,936`-token vocabulary, allocating `16,384 x 151,936 x 2 B = 4.64 GiB` for the logits tensor alone. By contrast, `forward_paged` (`src/mini_infra/model/qwen3.py:669-675`) slices only the **8 sampled final tokens** via `logits_indices` (`2.3 MiB`, `< 0.5 ms`).

---

## 💡 Conclusions & Bottleneck Attribution

### 1. Root Cause
1. **Why Paged Varlen FlashAttention beats `paged+eager` (~24.3x Prefill / -78% VRAM)**: Completely eliminates the per-layer `block table` gathers, GQA copies, and explicit `[B, H, Q_max, K_max]` score/softmax materialization that consumed **76.1%** of GPU time and +5.3 GiB of transient VRAM.
2. **Why Paged Varlen FlashAttention beats `dense+flash` (~10.3x Prefill / -80% VRAM)**:
   - Packed 1D Varlen stream eliminates **6.56x** left-padding across all 28 layers of linear projections, MLP, and Attention;
   - In-place layer-wise `slot_mapping` writes eliminate dual `present_key_values` residency and rectangular `DenseSlotCache` bloat;
   - Selective `logits_indices` `lm_head` projection eliminates the trailing **~120 ms / 4.64 GiB** full-sequence vocabulary projection.
3. **Why `paged+flash` and `dense+flash` converge to ~41 ms/step in Decode**: Theoretical weight-read time for `Qwen3-0.6B` is `< 4 ms`, whereas `cudaLaunchKernel` takes **50.5%** of total CUDA API time (`73,844` calls)—Decode is entirely capped by the **host Python & kernel-launch wall**, masking `paged+flash`'s 84.6% KV-read bandwidth savings.

### 2. Bottleneck Classification
- **Prefill Phase (Resolved)**: Transformed from `paged+eager`'s **Memory-Bandwidth / Score Materialization Bound** and `dense+flash`'s **Padding Compute + `lm_head` Capacity Bound** into compact, high-efficiency execution in `paged+flash` (~95 ms / 1.49 GiB).
- **Decode Phase (Current Top Bottleneck)**: **Host Python / CUDA Kernel Launch Overhead-Bound** (`cudaLaunchKernel` at 50.5%, wide GPU stream idle bubbles).

---

## 🛠️ Optimization Proposals & Action Items

- [ ] **P0 — Capture Decode Steps with CUDA Graph**: Pre-capture Paged Decode graphs for fixed concurrency buckets (e.g., `batch = 1, 2, 4, 8`) to collapse hundreds of per-step `cudaLaunchKernel` calls into a single `cudaGraphLaunch`, breaking the `~41 ms/step` host launch wall and unlocking the real bandwidth speedups of `-73% ~ -85%` KV-read reductions and Split-KV FlashDecoding.
- [ ] **P1 — Calibrate Split-KV Threshold & Reuse Scratchpad Buffers**: Pre-allocate reusable `partial_out` / `partial_lse` buffers inside `PagedRunner` (eliminating 2 `torch.empty` calls per layer) and raise the Split-KV trigger threshold for L4 so `L = 2048` avoids 28 extra reduction launches.
- [ ] **P2 — Lightweight Operator Fusion (Fused RMSNorm / RoPE / Residual Add)**: Further cut kernel launches and intermediate memory traffic from `vectorized_elementwise_kernel` (still `11.1% + 9.5% = 20.6%` in `paged+flash`).
- [ ] **P3 — Fairness Annotation for the Dense Baseline**: Keep the `Dense` baseline intact for historical comparability, while explicitly separating "Varlen zero-padding savings" from "selective `logits_indices` `lm_head` savings" when interpreting `dense+flash` vs. `paged+flash`.
