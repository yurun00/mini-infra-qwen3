"""GPU 测试：整步 Decode CUDA Graph（cuda-graph）与 eager 执行的数值等价性。

包含：
1. Runner 级（无需权重）：同一组 seq_inputs（teacher forcing）分别驱动 eager 与 cuda-graph 两个 PagedRunner，
   覆盖补齐伪序列（3 -> 4、5 -> 6）、恰好命中 cudagraph batch size、跨块追加、batch slot 退场复用与
   混批回落 eager，float32 下逐步 Logits 误差 <= 1e-5 且 Greedy Token 一致，并断言走图步确实发生重放；
2. 图输出池复用：weak_ref_tensor 脱钩 StorageImpl 引用计数，多桶输出共享同一私有池物理区间而不按桶累加；
3. 引擎生命周期：run_scheduler 返回后显存按引用计数立即释放（无 Runner <-> CUDA Graph 引用环）；
4. 模型级（需权重）：mini-infra verify cuda-graph 在 eager / flash 与 prefill-first / ragged-batch 下 100% Token 一致。

运行：pytest tests/gpu/parity/test_cuda_graph_parity.py
"""

from __future__ import annotations

import gc

import pytest
import torch

from mini_infra.core import PagedCacheConfig, SchedulerConfig, make_requests
from mini_infra.device import synchronize
from mini_infra.engine import BatchingMethod, EngineConfig, run_scheduler
from mini_infra.model import Qwen3Config, Qwen3ForCausalLM
from mini_infra.profiling import profile_scope
from mini_infra.verification.parity.compare_cuda_graph import execute_compare_cuda_graph
from mini_infra.worker import (
    CUDAGraphWrapper,
    InputBatch,
    PagedRunner,
    SeqInput,
    compute_cudagraph_batch_sizes,
)
from mini_infra.worker.cuda_graph import weak_ref_tensor

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU"),
]

_BLOCK_SIZE = 4
_NUM_BLOCKS = 128
_MAX_BLOCKS_PER_REQ = 16
_MAX_NUM_REQS = 6  # cudagraph batch sizes: (1, 2, 4, 6)


def _build_random_model(device: torch.device) -> Qwen3ForCausalLM:
    """输出依赖注意力历史的随机 tiny 模型（head_dim=16 满足 flash Kernel 约束，lm_head 解绑）。"""
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="float32",
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config).to(device).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(std=0.5)
    return model


class _StepDriver:
    """手工 block 分配的单步驱动器：两个 runner 共享同一份 block 分配序列与 seq_inputs。"""

    def __init__(self, runners: tuple[PagedRunner, PagedRunner]) -> None:
        self.runners = runners
        self.next_block_id = 1  # block 0 为 null block
        self.blocks_by_slot: dict[int, list[int]] = {}
        self.history_by_slot: dict[int, list[int]] = {}

    def _grow(self, batch_slot_idx: int, num_tokens: int) -> tuple[int, ...]:
        blocks = self.blocks_by_slot.setdefault(batch_slot_idx, [])
        new_blocks: list[int] = []
        while len(blocks) * _BLOCK_SIZE < num_tokens:
            blocks.append(self.next_block_id)
            new_blocks.append(self.next_block_id)
            self.next_block_id += 1
        return tuple(new_blocks)

    def step(
        self,
        prefills: dict[int, list[int]],
        decode_slots: list[int],
        retired_batch_slots: tuple[int, ...] = (),
    ) -> list[torch.Tensor]:
        """执行一步（Decode 在前、Prefill 在后），返回两个 runner 的 captured_logits 并推进历史。"""
        for batch_slot_idx in retired_batch_slots:
            del self.blocks_by_slot[batch_slot_idx]
            del self.history_by_slot[batch_slot_idx]
        seq_inputs: list[SeqInput] = []
        new_blocks_by_slot: list[tuple[int, tuple[int, ...]]] = []
        for batch_slot_idx in decode_slots:
            history = self.history_by_slot[batch_slot_idx]
            new_blocks = self._grow(batch_slot_idx, len(history))
            if new_blocks:
                new_blocks_by_slot.append((batch_slot_idx, new_blocks))
            seq_inputs.append(SeqInput(batch_slot_idx, (history[-1],), len(history) - 1))
        for batch_slot_idx, prompt in prefills.items():
            self.history_by_slot[batch_slot_idx] = list(prompt)
            new_blocks_by_slot.append(
                (batch_slot_idx, self._grow(batch_slot_idx, len(prompt)))
            )
            seq_inputs.append(SeqInput(batch_slot_idx, prompt, 0))

        outputs = [
            runner.execute_model(
                seq_inputs,
                new_blocks_by_slot=new_blocks_by_slot,
                retired_batch_slots=retired_batch_slots,
                should_capture_logits=True,
            )
            for runner in self.runners
        ]
        reference = outputs[0]
        # teacher forcing：两个 runner 均以 eager 参考 Token 推进历史
        for seq_input, token in zip(seq_inputs, reference.next_tokens):
            self.history_by_slot[seq_input.batch_slot_idx].append(token)
        assert outputs[0].next_tokens == outputs[1].next_tokens
        return [output.captured_logits for output in outputs]


@pytest.mark.parametrize("attention_backend", ["eager", "flash"])
def test_padded_decode_cudagraph_matches_eager_stepwise_logits(
    attention_backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    device = torch.device("cuda")
    model = _build_random_model(device)
    runners: list[PagedRunner] = []
    for is_cudagraph_enabled in (False, True):
        runner = PagedRunner(
            model,
            _BLOCK_SIZE,
            attention_backend=attention_backend,
            is_cudagraph_enabled=is_cudagraph_enabled,
        )
        runner.initialize_input_batch(
            _MAX_BLOCKS_PER_REQ, max_num_reqs=_MAX_NUM_REQS, max_num_tokens=128
        )
        runner.initialize_kv_cache(_NUM_BLOCKS)
        runners.append(runner)
    eager_runner, graph_runner = runners
    assert graph_runner.input_batch.cudagraph_batch_sizes == (1, 2, 4, 6)

    replayed_batch_sizes: list[int] = []
    original_call = CUDAGraphWrapper.__call__

    def spy_call(self: CUDAGraphWrapper, inputs):  # type: ignore[no-untyped-def]
        replayed_batch_sizes.append(inputs.input_ids.shape[0])
        return original_call(self, inputs)

    with torch.inference_mode():
        capture_profile = graph_runner.capture_model()
        assert capture_profile.captured_batch_sizes == (1, 2, 4, 6)
        assert capture_profile.capture_ms > 0.0
        assert capture_profile.capture_allocated_bytes >= 0
        assert capture_profile.capture_reserved_bytes >= 0
        assert (
            capture_profile.static_buffer_bytes
            == graph_runner.input_batch.static_buffer_bytes
        )
        monkeypatch.setattr(CUDAGraphWrapper, "__call__", spy_call)

        generator = torch.Generator().manual_seed(7)

        def prompt(length: int) -> list[int]:
            return torch.randint(1, 128, (length,), generator=generator).tolist()

        driver = _StepDriver((eager_runner, graph_runner))
        # (prefills, decode_slots, retired_batch_slots, 期望重放的 cudagraph batch size 或 None)
        script: list[
            tuple[dict[int, list[int]], list[int], tuple[int, ...], int | None]
        ] = [
            (
                {0: prompt(5), 1: prompt(9), 2: prompt(3), 3: prompt(12), 4: prompt(7)},
                [],
                (),
                None,
            ),
            ({}, [0, 1, 2, 3, 4], (), 6),  # 5 -> 6
            ({}, [0, 1, 2, 3, 4], (), 6),
            ({}, [0, 2, 3, 4], (1,), 4),  # 退场后恰为 4
            ({}, [0, 2, 3, 4], (), 4),
            ({1: prompt(6)}, [0, 2, 3, 4], (), None),  # 混批回落 eager，slot 1 复用
            ({}, [0, 1, 2, 3, 4], (), 6),
            ({}, [1, 2, 4], (0, 3), 4),  # 3 -> 4
            ({}, [1, 2, 4], (), 4),
            ({}, [1, 4], (2,), 2),
            ({}, [4], (1,), 1),
            ({}, [4], (), 1),
            ({5: prompt(4)}, [4], (), None),
            ({}, [4, 5], (), 2),
            ({}, [4, 5], (), 2),
        ]
        expected_replays: list[int] = []
        for prefills, decode_slots, retired, expected_size in script:
            eager_logits, graph_logits = driver.step(prefills, decode_slots, retired)
            torch.testing.assert_close(graph_logits, eager_logits, atol=1e-5, rtol=0)
            assert torch.isfinite(graph_logits).all()
            if expected_size is not None:
                expected_replays.append(expected_size)

    assert replayed_batch_sizes == expected_replays
    # 覆盖跨块追加：至少一条序列持有多个 physical block
    assert max(len(blocks) for blocks in driver.blocks_by_slot.values()) >= 4


def test_weak_ref_tensor_detaches_storage_and_shares_graph_output_pool() -> None:
    """weak_ref_tensor 不增加分配器活跃引用，使多桶 CUDA Graph 的大词表输出共享同一 graph pool 区间。"""
    device = torch.device("cuda")
    with pytest.raises(ValueError, match="连续"):
        weak_ref_tensor(torch.zeros((4, 8), device=device).t())

    torch.cuda.synchronize()
    for dtype in (torch.float32, torch.bfloat16):
        alloc_before = torch.cuda.memory_allocated()
        source = torch.randn((8, 1024), device=device, dtype=dtype)
        expected = source.clone()
        alloc_with_source = torch.cuda.memory_allocated()
        assert alloc_with_source > alloc_before
        weak_view = weak_ref_tensor(source)
        assert weak_view.data_ptr() == source.data_ptr()
        assert weak_view.shape == source.shape
        assert weak_view.stride() == source.stride()
        assert weak_view.dtype == dtype
        assert torch.equal(weak_view, expected)
        del source
        # 原张量销毁后显存立即释放（weak_view 不持有 StorageImpl 引用计数）
        assert torch.cuda.memory_allocated() - alloc_before == expected.nbytes
        del expected, weak_view

    # 11 个分桶 (sum(B)=295)，大词表输出 [B, 65536] bf16：若不复用输出块，常驻已分配显存将累加 ~36.9 MiB
    vocab_size = 65536
    weight = torch.randn((32, vocab_size), device=device, dtype=torch.bfloat16)
    embed = torch.randn((16, 32), device=device, dtype=torch.bfloat16)
    batch = InputBatch(
        max_num_reqs=64,
        max_num_tokens=64,
        max_blocks_per_req=2,
        block_size=4,
        device=device,
        cudagraph_batch_sizes=compute_cudagraph_batch_sizes(64),
    )

    def runnable(inputs):  # type: ignore[no-untyped-def]
        return embed[inputs.input_ids] @ weight

    with torch.inference_mode():
        wrapper = CUDAGraphWrapper()
        for batch_size in reversed(batch.cudagraph_batch_sizes):
            wrapper.warmup(runnable, batch.prepare_dummy_decode(batch_size))
        torch.cuda.synchronize()
        alloc_before_capture = torch.cuda.memory_allocated()

        for batch_size in reversed(batch.cudagraph_batch_sizes):
            wrapper.capture(runnable, batch.prepare_dummy_decode(batch_size))
        torch.cuda.synchronize()
        alloc_after_capture = torch.cuda.memory_allocated()

        unshared_output_bytes = (
            sum(batch.cudagraph_batch_sizes) * vocab_size * weight.element_size()
        )
        # 所有桶的 output 已在录制末尾释放回私有池，活跃已分配增量至多为捕获流 cuBLAS workspace（<< 未共享累加量）
        assert alloc_after_capture - alloc_before_capture < unshared_output_bytes // 3

        for batch_size in (64, 40, 8, 1):
            step_in = batch.prepare_dummy_decode(batch_size)
            step_in.input_ids.fill_(batch_size % 16)
            out = wrapper(step_in)
            torch.testing.assert_close(out, runnable(step_in), atol=0, rtol=0)


def test_cuda_graph_engine_is_freed_by_refcount() -> None:
    """run_scheduler 返回后 EngineCore（physical block pool + graph pool）须立即按引用计数释放，
    不得依赖循环 GC（否则连续运行会累积旧引擎显存、虚高 peak_allocated_mb）。"""
    device = torch.device("cuda")
    model = _build_random_model(device)
    config = EngineConfig(
        PagedCacheConfig(block_size=_BLOCK_SIZE, num_blocks=_NUM_BLOCKS),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=_MAX_NUM_REQS),
        is_cudagraph_enabled=True,
    )
    requests = make_requests([[1, 2, 3, 4, 5]] * 3, [4] * 3)
    run_scheduler(config, model, requests, stop_on_eos=False)  # 预热 Allocator 与 cuBLAS
    gc.disable()
    try:
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        result = run_scheduler(config, model, requests, stop_on_eos=False)
        assert result.cudagraph_capture_profile is not None
        assert result.cudagraph_capture_profile.captured_batch_sizes == (1, 2, 4, 6)
        assert result.cudagraph_capture_profile.capture_ms > 0.0
        assert result.cudagraph_capture_profile.static_buffer_bytes > 0
        del result
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated_before
    finally:
        gc.enable()


def test_cuda_graph_launch_profile_reduces_host_kernel_launches() -> None:
    """单步稳态 Decode 经 profile_scope(device=cuda) 剖析：eager 触发大量 kernel launch，
    cuda-graph 触发恰好 1 次 cudaGraphLaunch 且普通 kernel launch 锐减（仅图外采样算子）。"""
    device = torch.device("cuda")
    model = _build_random_model(device)
    profiles = {}
    for mode, is_cudagraph_enabled in (("eager", False), ("cuda_graph", True)):
        runner = PagedRunner(
            model,
            _BLOCK_SIZE,
            attention_backend="flash",
            is_cudagraph_enabled=is_cudagraph_enabled,
        )
        runner.initialize_input_batch(
            _MAX_BLOCKS_PER_REQ, max_num_reqs=2, max_num_tokens=64
        )
        runner.initialize_kv_cache(_NUM_BLOCKS)
        if is_cudagraph_enabled:
            runner.capture_model()
        with torch.inference_mode():
            # Prefill (5 tokens -> 2 blocks) + 1 步预热 Decode (pos=5，仍落在第 2 块)
            out = runner.execute_model(
                [SeqInput(0, [1, 2, 3, 4, 5], start_pos=0)],
                new_blocks_by_slot=[(0, (1, 2))],
            )
            out = runner.execute_model([SeqInput(0, (out.next_tokens[0],), start_pos=5)])
            synchronize(device)
            # 单步稳态 Decode（pos=6，零块表 H2D、零 gather）
            with profile_scope(device=device) as profiler:
                runner.execute_model([SeqInput(0, (out.next_tokens[0],), start_pos=6)])
                synchronize(device)
        launch_profile = profiler.get_launch_profile()
        assert launch_profile is not None
        profiles[mode] = launch_profile

    eager_prof = profiles["eager"]
    graph_prof = profiles["cuda_graph"]
    assert eager_prof.graph_launch_calls == 0
    assert eager_prof.kernel_launch_calls > 20
    assert graph_prof.graph_launch_calls == 1
    assert graph_prof.kernel_launch_calls < eager_prof.kernel_launch_calls
    assert graph_prof.raw_cuda_activity_event_count > 0


def test_cuda_graph_model_level_parity() -> None:
    assert execute_compare_cuda_graph(max_new_tokens=16) == 0
