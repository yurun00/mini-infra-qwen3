"""GPU 测试：整步 Decode CUDA Graph（cuda-graph）与 eager 执行的数值等价性。

包含：
1. Runner 级（无需权重）：同一组 seq_inputs（teacher forcing）分别驱动 eager 与 cuda-graph
   两个 ModelRunner，
   覆盖补齐伪序列（3 -> 4、5 -> 6）、恰好命中 cudagraph batch size、跨块追加、batch slot
   退场复用与
   混批回落 eager，float32 下逐步 Logits 与逐层落盘 K/V 误差 <= 1e-5、Greedy Token 一致、
   未分配物理块
   与活跃末块未写尾部保持全零，并断言走图步确实发生重放；
2. 图输出池复用：weak_ref_tensor 脱钩 StorageImpl 引用计数，多桶输出共享同一私有池物理区间
   而不按桶累加；
3. 引擎生命周期：run_scheduler 返回后显存按引用计数立即释放（无 Runner <-> CUDA Graph 引用
   环）；
4. 模型级（需权重）：mini-infra verify cuda-graph 在 flash backend 下校验逐步 Decode
   Logits、落盘 K/V、
   physical block pool / 非活跃 batch slot 隔离，以及 ragged-batch 调度端到端 100% Token
   一致。

运行：pytest tests/gpu/parity/test_cuda_graph_parity.py
"""

from __future__ import annotations

import gc
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest
import torch

from mini_infra.config import (
    BatchingMethod,
    CudaGraphMode,
    EngineConfig,
    PagedCacheConfig,
    SchedulerConfig,
)
from mini_infra.core import make_requests
from mini_infra.device import synchronize
from mini_infra.engine import (
    compute_host_submit_reduction,
    run_scheduler,
)
from mini_infra.model import ModelConfig, Qwen3Config, Qwen3ForCausalLM
from mini_infra.profiling import profile_scope
from mini_infra.verification.parity._pairwise_paged_runner import PairwisePagedRunner
from mini_infra.verification.parity.compare_cuda_graph import (
    execute_compare_cuda_graph,
)
from mini_infra.verification.smoke import save_model_dir
from mini_infra.worker import (
    BlockTableUpdate,
    CudaGraphWrapper,
    InputBatch,
    ModelRunner,
    PiecewiseCudaGraphWrapper,
    SeqInput,
    compute_cudagraph_batch_sizes,
    cudagraph_capture_stream,
    open_resource_pool,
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


@dataclass(frozen=True)
class _ReplayStep:
    """Runner 级多步回归脚本的单步指令（未填字段默认为空或期望走 eager）。"""

    prompts_by_batch_slot: dict[int, list[int]] = field(default_factory=dict)
    decode_batch_slots: list[int] = field(default_factory=list)
    retired_batch_slots: tuple[int, ...] = ()
    expected_replay_batch_size: int | None = None


def _build_random_model(device: torch.device) -> Qwen3ForCausalLM:
    """输出依赖注意力历史的随机 tiny 模型（head_dim=16 满足 flash Kernel 约束，lm_head 解
    绑）。"""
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


@pytest.fixture(scope="module")
def random_model_config(tmp_path_factory: pytest.TempPathFactory) -> ModelConfig:
    """将随机 tiny 模型落盘为模块级 ModelConfig，供 CUDA Graph 回归测试共享。"""
    return save_model_dir(
        _build_random_model(torch.device("cpu")),
        tmp_path_factory.mktemp("random_cudagraph_model"),
    )


@pytest.mark.parametrize("attention_backend", ["eager", "flash"])
def test_padded_decode_cudagraph_matches_eager_stepwise_logits(
    random_model_config: ModelConfig,
    attention_backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = torch.device("cuda")
    with PairwisePagedRunner(
        random_model_config,
        device,
        block_size=_BLOCK_SIZE,
        num_blocks=_NUM_BLOCKS,
        max_blocks_per_req=_MAX_BLOCKS_PER_REQ,
        max_num_reqs=_MAX_NUM_REQS,
        max_num_tokens=128,
        attention_backend=attention_backend,
    ) as pairwise_runner:
        replayed_batch_sizes: list[int] = []
        original_replay = CudaGraphWrapper.replay

        def spy_replay(self: CudaGraphWrapper, batch_size: int):  # type: ignore[no-untyped-def]
            replayed_batch_sizes.append(batch_size)
            return original_replay(self, batch_size)

        with torch.inference_mode():
            capture_profile = pairwise_runner.capture()
            assert capture_profile.captured_batch_sizes == (1, 2, 4, 6)
            assert capture_profile.capture_ms > 0.0
            assert capture_profile.capture_allocated_bytes >= 0
            assert capture_profile.capture_reserved_bytes >= 0
            assert (
                capture_profile.static_buffer_bytes
                == pairwise_runner.graph_runner.input_batch.static_buffer_bytes
            )
            monkeypatch.setattr(CudaGraphWrapper, "replay", spy_replay)

            generator = torch.Generator().manual_seed(7)

            def prompt(length: int) -> list[int]:
                return torch.randint(1, 128, (length,), generator=generator).tolist()

            script: list[_ReplayStep] = [
                _ReplayStep(
                    prompts_by_batch_slot={
                        0: prompt(5),
                        1: prompt(9),
                        2: prompt(3),
                        3: prompt(12),
                        4: prompt(7),
                    }
                ),
                _ReplayStep(
                    decode_batch_slots=[0, 1, 2, 3, 4], expected_replay_batch_size=6
                ),  # 5 -> 6
                _ReplayStep(
                    decode_batch_slots=[0, 1, 2, 3, 4], expected_replay_batch_size=6
                ),
                _ReplayStep(
                    decode_batch_slots=[0, 2, 3, 4],
                    retired_batch_slots=(1,),
                    expected_replay_batch_size=4,
                ),  # 退场后恰为 4
                _ReplayStep(
                    decode_batch_slots=[0, 2, 3, 4], expected_replay_batch_size=4
                ),
                _ReplayStep(
                    prompts_by_batch_slot={1: prompt(6)}, decode_batch_slots=[0, 2, 3, 4]
                ),  # 混批回落 eager，batch slot 1 复用
                _ReplayStep(
                    decode_batch_slots=[0, 1, 2, 3, 4], expected_replay_batch_size=6
                ),
                _ReplayStep(
                    decode_batch_slots=[1, 2, 4],
                    retired_batch_slots=(0, 3),
                    expected_replay_batch_size=4,
                ),  # 3 -> 4
                _ReplayStep(decode_batch_slots=[1, 2, 4], expected_replay_batch_size=4),
                _ReplayStep(
                    decode_batch_slots=[1, 4],
                    retired_batch_slots=(2,),
                    expected_replay_batch_size=2,
                ),
                _ReplayStep(
                    decode_batch_slots=[4],
                    retired_batch_slots=(1,),
                    expected_replay_batch_size=1,
                ),
                _ReplayStep(decode_batch_slots=[4], expected_replay_batch_size=1),
                _ReplayStep(
                    prompts_by_batch_slot={5: prompt(4)}, decode_batch_slots=[4]
                ),  # 混批回落 eager
                _ReplayStep(decode_batch_slots=[4, 5], expected_replay_batch_size=2),
                _ReplayStep(decode_batch_slots=[4, 5], expected_replay_batch_size=2),
            ]
            expected_replays: list[int] = []
            for step in script:
                baseline_logits, graph_logits = pairwise_runner.step(
                    prompts_by_batch_slot=step.prompts_by_batch_slot,
                    decode_batch_slots=step.decode_batch_slots,
                    retired_batch_slots=step.retired_batch_slots,
                )
                torch.testing.assert_close(
                    graph_logits, baseline_logits, atol=1e-5, rtol=0
                )
                assert torch.isfinite(graph_logits).all()
                if step.expected_replay_batch_size is not None:
                    expected_replays.append(step.expected_replay_batch_size)

        assert pairwise_runner.is_tokens_matched
        assert replayed_batch_sizes == expected_replays
        # 覆盖跨块追加：至少一条存活序列持有多个 physical block
        assert (
            max(
                len(pairwise_runner.manager.block_table(s))
                for s in pairwise_runner.history_by_batch_slot
            )
            >= 4
        )

        report = pairwise_runner.check_kv_and_isolation()
        assert report.is_kv_finite
        assert report.max_kv_error <= 1e-5
        assert report.is_pool_isolated
        assert report.is_padding_rows_trimmed
        assert report.is_inactive_batch_slots_isolated


@pytest.mark.parametrize("attention_backend", ["eager", "flash"])
def test_cudagraph_partial_sampled_single_token_step_matches_eager(
    random_model_config: ModelConfig,
    attention_backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """骨干 CUDA Graph 与图外 compute_logits 解耦：单 Token 步含不采样序列时仍重放图并与
    eager 数值一致。"""
    device = torch.device("cuda")
    replayed_batch_sizes: list[int] = []
    original_replay = CudaGraphWrapper.replay

    def spy_replay(self: CudaGraphWrapper, batch_size: int):  # type: ignore[no-untyped-def]
        replayed_batch_sizes.append(batch_size)
        return original_replay(self, batch_size)

    with open_resource_pool():
        eager_runner = ModelRunner(
            random_model_config,
            device,
            block_size=_BLOCK_SIZE,
            attention_backend=attention_backend,
            cudagraph_mode="none",
        )
        graph_runner = ModelRunner(
            random_model_config,
            device,
            block_size=_BLOCK_SIZE,
            attention_backend=attention_backend,
            cudagraph_mode="full-decode",
        )
        try:
            for runner in (eager_runner, graph_runner):
                runner.initialize_input_batch(
                    _MAX_BLOCKS_PER_REQ, max_num_reqs=4, max_num_tokens=64
                )
                runner.initialize_kv_cache(_NUM_BLOCKS)

            with torch.inference_mode():
                graph_runner.capture_model()
                monkeypatch.setattr(CudaGraphWrapper, "replay", spy_replay)

                prefill_inputs = [
                    SeqInput(0, [1, 2, 3], start_pos=0),
                    SeqInput(1, [4, 5], start_pos=0),
                    SeqInput(2, [6], start_pos=0),
                ]
                init_update = BlockTableUpdate(
                    new_blocks_by_batch_slot=[(0, (1, 2)), (1, (3, 4)), (2, (5, 6))]
                )
                eager_runner.execute_model(prefill_inputs, block_table_update=init_update)
                graph_runner.execute_model(prefill_inputs, block_table_update=init_update)

                partial_inputs = [
                    SeqInput(0, [10], start_pos=3, num_sampled_tokens=1),
                    SeqInput(1, [11], start_pos=2, num_sampled_tokens=0),
                    SeqInput(2, [12], start_pos=1, num_sampled_tokens=1),
                ]
                eager_out = eager_runner.execute_model(
                    partial_inputs, should_capture_logits=True
                )
                graph_out = graph_runner.execute_model(
                    partial_inputs, should_capture_logits=True
                )
                assert eager_out.captured_logits is not None
                assert graph_out.captured_logits is not None
                assert graph_out.captured_logits.shape == (
                    2,
                    random_model_config.vocab_size,
                )
                assert graph_out.next_tokens == eager_out.next_tokens
                torch.testing.assert_close(
                    graph_out.captured_logits,
                    eager_out.captured_logits,
                    atol=1e-5,
                    rtol=0,
                )

                none_sampled_inputs = [
                    SeqInput(0, [13], start_pos=4, num_sampled_tokens=0),
                    SeqInput(1, [14], start_pos=3, num_sampled_tokens=0),
                    SeqInput(2, [15], start_pos=2, num_sampled_tokens=0),
                ]
                none_out = graph_runner.execute_model(
                    none_sampled_inputs, should_capture_logits=True
                )
                assert none_out.next_tokens == []
                assert none_out.captured_logits is not None
                assert none_out.captured_logits.shape == (
                    0,
                    random_model_config.vocab_size,
                )
        finally:
            eager_runner.close()
            graph_runner.close()

    assert replayed_batch_sizes == [4, 4]


def test_weak_ref_tensor_detaches_storage_and_shares_graph_output_pool() -> None:
    """weak_ref_tensor 不增加分配器活跃引用，使多桶 CUDA Graph 的大词表输出共享同一 graph
    pool 区间。"""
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

    # 11 个分桶 (sum(B)=295)，大词表输出 [B, 65536] bf16：若不复用输出块，常驻已分配显存将
    # 累加 ~36.9 MiB
    vocab_size = 65536
    weight = torch.randn((32, vocab_size), device=device, dtype=torch.bfloat16)
    embed = torch.randn((16, 32), device=device, dtype=torch.bfloat16)
    batch_sizes = compute_cudagraph_batch_sizes(64)
    batch = InputBatch(
        max_num_reqs=64,
        max_num_tokens=64,
        max_blocks_per_req=2,
        block_size=4,
        device=device,
    )

    def runnable(inputs):  # type: ignore[no-untyped-def]
        return embed[inputs.input_ids] @ weight

    with torch.inference_mode():
        wrapper = CudaGraphWrapper()
        with cudagraph_capture_stream(device):
            for batch_size in reversed(batch_sizes):
                wrapper.warmup(runnable, batch.prepare_dummy_full_decode(batch_size))
            torch.cuda.synchronize()
            alloc_before_capture = torch.cuda.memory_allocated()

            for batch_size in reversed(batch_sizes):
                wrapper.capture(runnable, batch.prepare_dummy_full_decode(batch_size))
            torch.cuda.synchronize()
        alloc_after_capture = torch.cuda.memory_allocated()

        unshared_output_bytes = sum(batch_sizes) * vocab_size * weight.element_size()
        # warmup 与 capture 共享同一非默认录制流（cuBLAS workspace 已提前建在默认池），
        # 且所有桶的 output 在录制末尾释放回私有池，活跃已分配增量远小于未共享累加量
        assert alloc_after_capture - alloc_before_capture < unshared_output_bytes // 3

        for batch_size in (64, 40, 8, 1):
            step_in = batch.prepare_dummy_full_decode(batch_size)
            step_in.input_ids.fill_(batch_size % 16)
            out = wrapper.replay(batch_size)
            torch.testing.assert_close(out, runnable(step_in), atol=0, rtol=0)


def test_cuda_graph_engine_is_freed_by_refcount(tmp_path: Path) -> None:
    """run_scheduler 返回后 EngineCore（physical block pool + graph pool）须立即按引用计数
    释放，
    不得依赖循环 GC（否则连续运行会累积旧引擎显存、虚高 peak_allocated_mb）。"""
    device = torch.device("cuda")
    model_config = save_model_dir(
        _build_random_model(torch.device("cpu")), tmp_path / "random_model"
    )
    config = EngineConfig(
        PagedCacheConfig(block_size=_BLOCK_SIZE, num_blocks=_NUM_BLOCKS),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=_MAX_NUM_REQS),
        cudagraph_mode=CudaGraphMode.FULL_DECODE,
    )
    requests = make_requests([[1, 2, 3, 4, 5]] * 3, [4] * 3)
    run_scheduler(
        config, model_config, device, requests, stop_on_eos=False
    )  # 预热 Allocator 与 cuBLAS
    gc.disable()
    try:
        torch.cuda.synchronize()
        allocated_before = torch.cuda.memory_allocated()
        result = run_scheduler(config, model_config, device, requests, stop_on_eos=False)
        assert result.cudagraph_capture_profile is not None
        assert result.cudagraph_capture_profile.captured_batch_sizes == (1, 2, 4, 6)
        assert result.cudagraph_capture_profile.capture_ms > 0.0
        assert result.cudagraph_capture_profile.static_buffer_bytes > 0
        del result
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated_before
    finally:
        gc.enable()


def test_cuda_graph_launch_profile_reduces_host_kernel_launches(
    random_model_config: ModelConfig,
) -> None:
    """单步稳态 Decode 经 profile_scope(device=cuda) 剖析：eager 触发大量 kernel launch，
    cuda-graph 触发恰好 1 次 cudaGraphLaunch 且普通 kernel launch 锐减（仅图外 lm_head 与
    采样算子）。"""
    device = torch.device("cuda")
    profiles = {}
    mode_pairs: tuple[tuple[str, CudaGraphMode], ...] = (
        ("eager", "none"),
        ("cuda_graph", "full-decode"),
    )
    with open_resource_pool():
        for mode, cudagraph_mode in mode_pairs:
            runner = ModelRunner(
                random_model_config,
                device,
                _BLOCK_SIZE,
                attention_backend="flash",
                cudagraph_mode=cudagraph_mode,
            )
            try:
                runner.initialize_input_batch(
                    _MAX_BLOCKS_PER_REQ, max_num_reqs=2, max_num_tokens=64
                )
                runner.initialize_kv_cache(_NUM_BLOCKS)
                if cudagraph_mode != "none":
                    runner.capture_model()
                with torch.inference_mode():
                    # Prefill (5 tokens -> 2 blocks) + 1 步预热 Decode (pos=5)
                    out = runner.execute_model(
                        [SeqInput(0, [1, 2, 3, 4, 5], start_pos=0)],
                        block_table_update=BlockTableUpdate(
                            new_blocks_by_batch_slot=[(0, (1, 2))]
                        ),
                    )
                    out = runner.execute_model(
                        [SeqInput(0, (out.next_tokens[0],), start_pos=5)]
                    )
                    synchronize(device)
                    # 单步稳态 Decode（pos=6，零块表 H2D、零 gather）
                    with profile_scope(device=device) as profiler:
                        runner.execute_model(
                            [SeqInput(0, (out.next_tokens[0],), start_pos=6)]
                        )
                        synchronize(device)
                launch_profile = profiler.get_launch_profile()
                assert launch_profile is not None
                profiles[mode] = launch_profile
            finally:
                runner.close()

    eager_prof = profiles["eager"]
    graph_prof = profiles["cuda_graph"]
    assert eager_prof.graph_launch_calls == 0
    assert eager_prof.kernel_launch_calls > 20
    assert graph_prof.graph_launch_calls == 1
    assert graph_prof.kernel_launch_calls < eager_prof.kernel_launch_calls
    assert graph_prof.raw_cuda_activity_event_count > 0


def test_cuda_graph_reduces_decode_host_submit_ms(tmp_path: Path) -> None:
    """CUDA 下 StepTimer 将 Host 提交耗时（host_submit_ms）与设备执行耗时（model_ms）正交
    拆解：
    开启 cuda-graph 后纯 Decode 步平均 Host 提交耗时相对 eager 显著下降。"""
    device = torch.device("cuda")
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="bfloat16",
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16).eval()
    model_config = save_model_dir(model, tmp_path / "bf16_8l")
    requests = make_requests([[1, 2, 3, 4, 5, 6, 7, 8]] * 2, [12] * 2)
    base_cfg = EngineConfig(
        PagedCacheConfig(block_size=_BLOCK_SIZE, num_blocks=_NUM_BLOCKS),
        batching_method=BatchingMethod.CONTINUOUS,
        scheduler_config=SchedulerConfig(max_running_requests=2),
        attention_backend="flash",
    )
    with open_resource_pool():
        # 预热一次吸收 Triton JIT 与 Allocator 冷启动
        run_scheduler(
            base_cfg,
            model_config,
            device,
            requests[:1],
            stop_on_eos=False,
        )
        eager_res = run_scheduler(
            base_cfg,
            model_config,
            device,
            requests,
            stop_on_eos=False,
        )
        graph_res = run_scheduler(
            replace(base_cfg, cudagraph_mode=CudaGraphMode.FULL_DECODE),
            model_config,
            device,
            requests,
            stop_on_eos=False,
        )

    eager_sm = eager_res.schedule_metrics
    graph_sm = graph_res.schedule_metrics
    assert eager_sm.num_decode_steps > 0 and graph_sm.num_decode_steps > 0
    assert eager_sm.host_submit_ms == pytest.approx(
        sum(e.host_submit_ms for e in eager_res.events)
    )
    assert graph_sm.host_submit_ms == pytest.approx(
        sum(e.host_submit_ms for e in graph_res.events)
    )
    assert eager_sm.mean_decode_host_submit_ms > 0.0
    assert graph_sm.mean_decode_host_submit_ms > 0.0
    reduction = compute_host_submit_reduction(
        eager_sm.mean_decode_host_submit_ms, graph_sm.mean_decode_host_submit_ms
    )
    assert reduction is not None and reduction > 0.5, (
        f"expected >50% host_submit_ms reduction, got eager={eager_sm.mean_decode_host_submit_ms:.3f}ms "
        f"vs graph={graph_sm.mean_decode_host_submit_ms:.3f}ms ({reduction})"
    )


def test_cuda_graph_model_level_parity() -> None:
    assert execute_compare_cuda_graph(max_new_tokens=16) == 0


@pytest.mark.parametrize("attention_backend", ["eager", "flash"])
@pytest.mark.parametrize("cudagraph_mode", ["piecewise", "full-and-piecewise"])
def test_piecewise_and_full_and_piecewise_match_eager_stepwise_logits(
    random_model_config: ModelConfig,
    attention_backend: str,
    cudagraph_mode: CudaGraphMode,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L4 真机校验 piecewise / full-and-piecewise 在 Prefill / MIXED / Decode 逐步 Logits
    <= 1e-5、整池 K/V 隔离与精确图分派。"""
    device = torch.device("cuda")
    with PairwisePagedRunner(
        random_model_config,
        device,
        block_size=_BLOCK_SIZE,
        num_blocks=_NUM_BLOCKS,
        max_blocks_per_req=_MAX_BLOCKS_PER_REQ,
        max_num_reqs=_MAX_NUM_REQS,
        max_num_tokens=64,
        attention_backend=attention_backend,  # type: ignore[arg-type]
        cudagraph_mode=cudagraph_mode,
    ) as pairwise_runner:
        dispatch_log: list[tuple[str, int]] = []
        orig_full_replay = CudaGraphWrapper.replay
        orig_pw_replay = PiecewiseCudaGraphWrapper.replay

        def spy_full(self: CudaGraphWrapper, batch_size: int):  # type: ignore[no-untyped-def]
            dispatch_log.append(("full", batch_size))
            return orig_full_replay(self, batch_size)

        def spy_pw(
            self: PiecewiseCudaGraphWrapper,
            num_padded_tokens: int,
            attn_metadata,
            attn_backend,
            kv_pools,
        ):  # type: ignore[no-untyped-def]
            dispatch_log.append(("piecewise", num_padded_tokens))
            return orig_pw_replay(
                self,
                num_padded_tokens,
                attn_metadata,
                attn_backend,
                kv_pools,
            )

        with torch.inference_mode():
            profile = pairwise_runner.capture()
            assert profile.cudagraph_mode == cudagraph_mode
            assert profile.piecewise is not None
            assert (
                profile.piecewise.num_segments
                == random_model_config.arch_config.num_hidden_layers + 1
            )
            assert profile.piecewise.workspace_bytes > 0
            assert profile.piecewise.captured_token_sizes == (
                1,
                2,
                4,
                8,
                16,
                24,
                32,
                40,
                48,
                56,
                64,
            )
            if cudagraph_mode == "full-and-piecewise":
                assert profile.captured_batch_sizes == (1, 2, 4, 6)
            else:
                assert profile.captured_batch_sizes == ()

            monkeypatch.setattr(CudaGraphWrapper, "replay", spy_full)
            monkeypatch.setattr(PiecewiseCudaGraphWrapper, "replay", spy_pw)

            generator = torch.Generator().manual_seed(17)

            def prompt(length: int) -> list[int]:
                return torch.randint(1, 128, (length,), generator=generator).tolist()

            # 覆盖 Prefill（29->32）、Decode（5->6 或 5->8）、退场复用与 MIXED（10->16）
            steps = [
                (
                    {0: prompt(5), 1: prompt(9), 2: prompt(3), 3: prompt(12)},
                    [],
                    (),
                    ("piecewise", 32),
                ),
                (
                    {},
                    [0, 1, 2, 3],
                    (),
                    ("full", 4)
                    if cudagraph_mode == "full-and-piecewise"
                    else ("piecewise", 4),
                ),
                (
                    {4: prompt(7)},
                    [0, 1, 2, 3],
                    (),
                    ("piecewise", 16),  # 4 + 7 = 11 -> 16
                ),
                (
                    {},
                    [0, 1, 2, 3, 4],
                    (),
                    ("full", 6)
                    if cudagraph_mode == "full-and-piecewise"
                    else ("piecewise", 8),
                ),
                (
                    {1: prompt(6)},
                    [0, 2, 3, 4],
                    (1,),  # 退场 slot 1 并在同一步复用
                    ("piecewise", 16),  # 4 + 6 = 10 -> 16
                ),
                (
                    {},
                    [0, 1, 4],
                    (2, 3),
                    ("full", 4)
                    if cudagraph_mode == "full-and-piecewise"
                    else ("piecewise", 4),
                ),
                (
                    {2: prompt(5)},
                    [0, 1, 4],
                    (),
                    ("piecewise", 8),  # 3 + 5 = 8 恰好命中桶
                ),
            ]
            expected_dispatch: list[tuple[str, int]] = []
            for prompts_map, decode_slots, retired, expected_entry in steps:
                base_logits, graph_logits = pairwise_runner.step(
                    prompts_by_batch_slot=prompts_map,
                    decode_batch_slots=decode_slots,
                    retired_batch_slots=retired,
                )
                torch.testing.assert_close(graph_logits, base_logits, atol=1e-5, rtol=0)
                assert torch.isfinite(graph_logits).all()
                expected_dispatch.append(expected_entry)

        assert dispatch_log == expected_dispatch
        assert pairwise_runner.is_tokens_matched
        assert max(pairwise_runner.step_logit_errors) <= 1e-5
        report = pairwise_runner.check_kv_and_isolation()
        assert report.is_kv_finite
        assert report.max_kv_error <= 1e-5
        assert report.is_pool_isolated
        assert report.is_padding_rows_trimmed
        assert report.is_inactive_batch_slots_isolated


@pytest.mark.parametrize("attention_backend", ["eager", "flash"])
def test_piecewise_chunked_prefill_partial_sampling_and_oversize_fallback(
    random_model_config: ModelConfig,
    attention_backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 Piecewise 对 Chunked Prefill 不采样、MIXED 部分采样与超 1024 Token 回落 eager
    的数值等价性。"""
    device = torch.device("cuda")
    replayed_tokens: list[int] = []
    orig_replay = PiecewiseCudaGraphWrapper.replay

    def spy_replay(self, num_padded_tokens, *args, **kwargs):  # type: ignore[no-untyped-def]
        replayed_tokens.append(num_padded_tokens)
        return orig_replay(self, num_padded_tokens, *args, **kwargs)

    with open_resource_pool():
        eager_runner = ModelRunner(
            random_model_config,
            device,
            block_size=16,
            attention_backend=attention_backend,  # type: ignore[arg-type]
            cudagraph_mode="none",
        )
        pw_runner = ModelRunner(
            random_model_config,
            device,
            block_size=16,
            attention_backend=attention_backend,  # type: ignore[arg-type]
            cudagraph_mode="piecewise",
        )
        try:
            for runner in (eager_runner, pw_runner):
                runner.initialize_input_batch(
                    max_blocks_per_req=70, max_num_reqs=4, max_num_tokens=1100
                )
                runner.initialize_kv_cache(num_blocks=120)

            with torch.inference_mode():
                profile = pw_runner.capture_model()
                assert profile.piecewise is not None
                assert profile.piecewise.captured_token_sizes[-1] == 1024
                monkeypatch.setattr(PiecewiseCudaGraphWrapper, "replay", spy_replay)

                # 1. 中间 Chunked Prefill（全不采样，10 tokens -> 补齐到 16）
                chunk_1 = [
                    SeqInput(0, list(range(1, 11)), start_pos=0, num_sampled_tokens=0)
                ]
                blocks_1 = BlockTableUpdate(new_blocks_by_batch_slot=[(0, (1, 2))])
                e1 = eager_runner.execute_model(
                    chunk_1, block_table_update=blocks_1, should_capture_logits=True
                )
                g1 = pw_runner.execute_model(
                    chunk_1, block_table_update=blocks_1, should_capture_logits=True
                )
                assert g1.next_tokens == [] and e1.next_tokens == []
                assert g1.captured_logits is not None and g1.captured_logits.shape[0] == 0

                # 2. MIXED 部分采样：slot 1 首次 Prefill + slot 0 尾块 Chunk（15 -> 16）
                mixed_2 = [
                    SeqInput(1, list(range(20, 26)), start_pos=0, num_sampled_tokens=1),
                    SeqInput(0, list(range(11, 20)), start_pos=10, num_sampled_tokens=1),
                ]
                blocks_2 = BlockTableUpdate(new_blocks_by_batch_slot=[(1, (3,))])
                e2 = eager_runner.execute_model(
                    mixed_2, block_table_update=blocks_2, should_capture_logits=True
                )
                g2 = pw_runner.execute_model(
                    mixed_2, block_table_update=blocks_2, should_capture_logits=True
                )
                assert g2.next_tokens == e2.next_tokens
                assert e2.captured_logits is not None and g2.captured_logits is not None
                torch.testing.assert_close(
                    g2.captured_logits, e2.captured_logits, atol=1e-5, rtol=0
                )

                # 3. 超出最大 Piecewise 桶（1040 > 1024）自动回落 eager，不触发 replay
                oversize_tokens = [1 + (i % 100) for i in range(1040)]
                oversize_blocks = tuple(range(10, 10 + 65))
                oversize_update = BlockTableUpdate(
                    new_blocks_by_batch_slot=[(2, oversize_blocks)]
                )
                oversize_in = [
                    SeqInput(2, oversize_tokens, start_pos=0, num_sampled_tokens=1)
                ]
                e3 = eager_runner.execute_model(
                    oversize_in,
                    block_table_update=oversize_update,
                    should_capture_logits=True,
                )
                g3 = pw_runner.execute_model(
                    oversize_in,
                    block_table_update=oversize_update,
                    should_capture_logits=True,
                )
                assert g3.next_tokens == e3.next_tokens
                assert e3.captured_logits is not None and g3.captured_logits is not None
                torch.testing.assert_close(
                    g3.captured_logits, e3.captured_logits, atol=1e-5, rtol=0
                )
        finally:
            eager_runner.close()
            pw_runner.close()

    assert replayed_tokens == [16, 16]


def test_full_and_piecewise_shared_pool_and_refcount_cleanup(
    random_model_config: ModelConfig,
) -> None:
    """full-and-piecewise 共享 graph pool 复用显存，gc.disable() 下销毁后显存按引用计数
    归零。"""
    device = torch.device("cuda")

    def _run_once() -> None:
        runner = ModelRunner(
            random_model_config,
            device,
            block_size=_BLOCK_SIZE,
            attention_backend="flash",
            cudagraph_mode="full-and-piecewise",
        )
        runner.initialize_input_batch(
            _MAX_BLOCKS_PER_REQ, max_num_reqs=4, max_num_tokens=64
        )
        runner.initialize_kv_cache(_NUM_BLOCKS)
        with torch.inference_mode():
            profile = runner.capture_model()
            assert profile.cudagraph_mode == "full-and-piecewise"
            assert profile.captured_batch_sizes == (1, 2, 4)
            assert profile.piecewise is not None
            assert profile.piecewise.captured_token_sizes[-1] == 64
            assert profile.piecewise.workspace_bytes > 0
            out = runner.execute_model(
                [SeqInput(0, [1, 2, 3, 4, 5], start_pos=0)],
                block_table_update=BlockTableUpdate(
                    new_blocks_by_batch_slot=[(0, (1, 2))]
                ),
            )
            assert out.executed_cudagraph_mode is CudaGraphMode.PIECEWISE
            assert out.cudagraph_bucket_tokens >= 5
            assert out.decode_num_splits == 0
            dec_out = runner.execute_model(
                [SeqInput(0, (out.next_tokens[0],), start_pos=5)]
            )
            assert dec_out.executed_cudagraph_mode is CudaGraphMode.FULL_DECODE
            assert dec_out.cudagraph_bucket_tokens == 1
            assert dec_out.decode_num_splits >= 1

    with open_resource_pool():
        # 预热一次吸收权重缓存、Triton JIT 与 Allocator 冷启动
        _run_once()
        gc.disable()
        try:
            torch.cuda.synchronize()
            allocated_before = torch.cuda.memory_allocated()
            _run_once()
            torch.cuda.synchronize()
            assert torch.cuda.memory_allocated() == allocated_before
        finally:
            gc.enable()


def test_piecewise_launch_profile_reduces_mixed_host_kernel_launches(
    tmp_path: Path,
) -> None:
    """稳态 MIXED 步经 profile_scope 剖析：piecewise 触发 L + 1 次 cudaGraphLaunch，普通
    kernel launch 锐减且 host_submit_ms 显著下降。"""
    device = torch.device("cuda")
    torch.manual_seed(0)
    num_layers = 8
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        torch_dtype="bfloat16",
        tie_word_embeddings=False,
    )
    model = Qwen3ForCausalLM(config).to(dtype=torch.bfloat16).eval()
    model_config = save_model_dir(model, tmp_path / "bf16_8l_mixed")

    profiles = {}
    host_submit_by_mode: dict[str, float] = {}
    mode_pairs: tuple[tuple[str, CudaGraphMode], ...] = (
        ("eager", "none"),
        ("piecewise", "piecewise"),
    )
    with open_resource_pool():
        for label, cg_mode in mode_pairs:
            runner = ModelRunner(
                model_config,
                device,
                block_size=16,
                attention_backend="flash",
                cudagraph_mode=cg_mode,
            )
            try:
                runner.initialize_input_batch(
                    max_blocks_per_req=8, max_num_reqs=4, max_num_tokens=64
                )
                runner.initialize_kv_cache(num_blocks=32)
                if cg_mode != "none":
                    runner.capture_model()
                with torch.inference_mode():
                    # slot 0 先 Prefill（4 tokens）后 MIXED；slot 1 以 12-token chunk 混批
                    init_out = runner.execute_model(
                        [SeqInput(0, [1, 2, 3, 4], start_pos=0)],
                        block_table_update=BlockTableUpdate(
                            new_blocks_by_batch_slot=[(0, (1, 2))]
                        ),
                    )
                    runner.execute_model(
                        [
                            SeqInput(0, (init_out.next_tokens[0],), start_pos=4),
                            SeqInput(
                                1, list(range(10, 22)), start_pos=0, num_sampled_tokens=0
                            ),
                        ],
                        block_table_update=BlockTableUpdate(
                            new_blocks_by_batch_slot=[(1, (3, 4))]
                        ),
                    )
                    synchronize(device)

                    # 计时 10 步 MIXED 的 host_submit_ms（1 Decode + 12 Prefill -> 16）
                    submit_samples: list[float] = []
                    for step_idx in range(10):
                        step_out = runner.execute_model(
                            [
                                SeqInput(
                                    0,
                                    (init_out.next_tokens[0],),
                                    start_pos=5 + step_idx,
                                ),
                                SeqInput(
                                    1,
                                    list(range(22, 34)),
                                    start_pos=12,
                                    num_sampled_tokens=0,
                                ),
                            ]
                        )
                        submit_samples.append(step_out.host_submit_ms)
                    host_submit_by_mode[label] = sum(submit_samples) / len(submit_samples)

                    synchronize(device)
                    with profile_scope(device=device) as profiler:
                        runner.execute_model(
                            [
                                SeqInput(0, (init_out.next_tokens[0],), start_pos=15),
                                SeqInput(
                                    1,
                                    list(range(22, 34)),
                                    start_pos=12,
                                    num_sampled_tokens=0,
                                ),
                            ]
                        )
                        synchronize(device)
                launch_profile = profiler.get_launch_profile()
                assert launch_profile is not None
                profiles[label] = launch_profile
            finally:
                runner.close()

    eager_prof = profiles["eager"]
    pw_prof = profiles["piecewise"]
    assert eager_prof.graph_launch_calls == 0
    assert pw_prof.graph_launch_calls == num_layers + 1
    assert pw_prof.kernel_launch_calls < eager_prof.kernel_launch_calls // 2
    reduction = compute_host_submit_reduction(
        host_submit_by_mode["eager"], host_submit_by_mode["piecewise"]
    )
    assert reduction is not None and reduction > 0.35, (
        f"expected >35% MIXED host_submit_ms reduction, got "
        f"eager={host_submit_by_mode['eager']:.3f}ms vs "
        f"piecewise={host_submit_by_mode['piecewise']:.3f}ms ({reduction})"
    )
