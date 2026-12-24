"""GPU 测试：验证真实 Qwen3 模型在 Continuous Batching 与 Serial Generate 下的逐 Token 完
全对齐。

需要 GPU 和已下载的权重；不满足时自动跳过。
运行：pytest tests/gpu/parity/test_continuous_parity.py
"""

from __future__ import annotations

import pytest
import torch

from mini_infra.core import (
    ChunkedPrefillConfig,
    DenseCacheConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    TokenBudgetConfig,
    make_requests,
)
from mini_infra.engine import (
    BatchingMethod,
    EngineConfig,
    Qwen3Tokenizer,
    run_scheduler,
)
from mini_infra.entrypoints import GenerationOptions, generate
from mini_infra.model import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    ModelConfig,
    resolve_model_directory,
)
from mini_infra.verification.numerics import FLOAT32_LOGITS_ATOL, logits_abs_error
from mini_infra.worker import WorkerResourcePool

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_continuous_batching_gpu_parity() -> None:
    device = torch.device("cuda")
    model_dir = resolve_model_directory(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    tokenizer = Qwen3Tokenizer(model_dir)
    model_config = ModelConfig.from_pretrained(model_dir, dtype="float32")

    prompts = [
        "你好，请介绍一下 Python 语言的优点。",
        "什么是连续批处理（Continuous Batching）？",
        "用简短的语言写一首关于夏天的五言绝句。",
    ]
    budgets = [12, 8, 16]
    prompt_tokens = [tokenizer.encode(p) for p in prompts]
    requests = make_requests(prompt_tokens, budgets, arrival_times_ms=[0.0, 2.0, 4.0])

    eos_token_id = tokenizer.eos_token_id or -1

    with WorkerResourcePool() as pool:
        # 1. 运行连续批处理（容量 2，测试 batch slot 复用）
        cont_result = run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(max_running_requests=2),
            ),
            model_config,
            device,
            requests,
            eos_token_id=eos_token_id,
            stop_on_eos=False,
            resource_pool=pool,
        )

        # 2. 运行固定批处理作为对比
        fixed_result = run_scheduler(
            EngineConfig(
                DenseCacheConfig(),
                batching_method=BatchingMethod.FIXED,
                scheduler_config=SchedulerConfig(max_running_requests=2),
            ),
            model_config,
            device,
            requests,
            eos_token_id=eos_token_id,
            stop_on_eos=False,
            resource_pool=pool,
        )

        paged_result = run_scheduler(
            EngineConfig(
                PagedCacheConfig(block_size=16),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(max_running_requests=2),
            ),
            model_config,
            device,
            requests,
            eos_token_id=eos_token_id,
            stop_on_eos=False,
            resource_pool=pool,
        )

        # token-budget 调度：预算 2（= 并发上限）每次 Prefill 均为 oversize prefill；
        # 预算 32 可入场多请求
        token_budget_results = {
            (kv_cache_config.kind, token_budget): run_scheduler(
                EngineConfig(
                    kv_cache_config,
                    batching_method=BatchingMethod.CONTINUOUS,
                    scheduler_config=SchedulerConfig(
                        max_running_requests=2,
                        batching_policy=TokenBudgetConfig(token_budget),
                    ),
                ),
                model_config,
                device,
                requests,
                eos_token_id=eos_token_id,
                stop_on_eos=False,
                resource_pool=pool,
            )
            for kv_cache_config in (
                DenseCacheConfig(),
                PagedCacheConfig(block_size=16),
            )
            for token_budget in (2, 32)
        }

        # chunked-prefill 调度（仅 Paged）：预算 2（= 并发上限，每请求每步 1 个 Token）、8
        # （Prompt 被切成多个 chunk）、
        # 256（整段 Prompt 一步写满，退化为 prefill-first 的 Prefill 形态）
        chunked_results = {
            token_budget: run_scheduler(
                EngineConfig(
                    PagedCacheConfig(block_size=16),
                    batching_method=BatchingMethod.CONTINUOUS,
                    scheduler_config=SchedulerConfig(
                        max_running_requests=2,
                        batching_policy=ChunkedPrefillConfig(token_budget),
                    ),
                ),
                model_config,
                device,
                requests,
                eos_token_id=eos_token_id,
                stop_on_eos=False,
                resource_pool=pool,
            )
            for token_budget in (2, 8, 256)
        }

        # ragged-batch 调度（仅 Paged，覆盖 eager 与 flash 两种 attention backend）：
        # 预算 2（= 并发上限，极限混批）、8（多 chunk 与 Decode 混批）、256（单步吸收长
        # Prompt）
        ragged_results = {
            (attention_backend, token_budget): run_scheduler(
                EngineConfig(
                    PagedCacheConfig(block_size=16),
                    batching_method=BatchingMethod.CONTINUOUS,
                    scheduler_config=SchedulerConfig(
                        max_running_requests=2,
                        batching_policy=RaggedBatchConfig(token_budget),
                    ),
                    attention_backend=attention_backend,
                ),
                model_config,
                device,
                requests,
                eos_token_id=eos_token_id,
                stop_on_eos=False,
                resource_pool=pool,
            )
            for attention_backend in ("eager", "flash")
            for token_budget in (2, 8, 256)
        }

        # 3. 逐个请求运行单请求 generate 作为 Golden Truth
        single_config = EngineConfig(DenseCacheConfig())
        single_opts = GenerationOptions(eos_token_id=eos_token_id, stop_on_eos=False)
        golden_tokens: list[list[int]] = []
        for p_tokens, budget in zip(prompt_tokens, budgets):
            gen_res = generate(
                single_config,
                model_config,
                device,
                [p_tokens],
                budget,
                options=single_opts,
                resource_pool=pool,
            )
            golden_tokens.append(gen_res.sequences[0].token_ids)

    # 4. 严格逐 Token 比对
    for request_idx, expected in enumerate(golden_tokens):
        cont_tokens = cont_result.sequences[request_idx].token_ids
        fixed_tokens = fixed_result.sequences[request_idx].token_ids
        assert cont_tokens == expected, (
            f"Continuous batching output divergence for req {request_idx}: got {cont_tokens}, expected {expected}"
        )
        assert paged_result.sequences[request_idx].token_ids == expected, (
            f"Paged continuous batching output divergence for req {request_idx}"
        )
        assert fixed_tokens == expected, (
            f"Fixed batching output divergence for req {request_idx}: got {fixed_tokens}, expected {expected}"
        )
        for key, budgeted in token_budget_results.items():
            assert budgeted.sequences[request_idx].token_ids == expected, (
                f"token-budget {key} output divergence for req {request_idx}"
            )

        for token_budget, chunked in chunked_results.items():
            assert chunked.sequences[request_idx].token_ids == expected, (
                f"chunked-prefill token_budget={token_budget} output divergence for req {request_idx}"
            )

        for (attention_backend, token_budget), ragged in ragged_results.items():
            assert ragged.sequences[request_idx].token_ids == expected, (
                f"ragged-batch backend={attention_backend} token_budget={token_budget} "
                f"output divergence for req {request_idx}"
            )
    for token_budget, chunked in chunked_results.items():
        assert chunked.schedule_metrics.max_prefill_step_tokens <= token_budget
        assert chunked.schedule_metrics.num_oversize_prefill_steps == 0
    for (_, token_budget), ragged in ragged_results.items():
        assert ragged.schedule_metrics.max_prefill_step_tokens <= token_budget
        assert ragged.schedule_metrics.num_oversize_prefill_steps == 0
        assert ragged.batch_info.padding_efficiency == pytest.approx(1.0)
    assert ragged_results[("eager", 8)].schedule_metrics.num_mixed_steps > 0
    assert ragged_results[("flash", 8)].schedule_metrics.num_mixed_steps > 0
    # 预算 2 把每个 Prompt 逐 Token 切分：chunk 数远多于请求数
    assert chunked_results[2].schedule_metrics.num_prefill_chunks > len(requests)
    assert chunked_results[256].schedule_metrics.num_prefill_chunks == len(requests)

    # 5. 指标健康检查
    assert cont_result.metrics.e2e_wall_ms > 0
    assert cont_result.memory.peak_allocated_mb > 0
    assert len(cont_result.request_metrics) == len(requests)
    for rm in cont_result.request_metrics:
        assert rm.num_output_tokens > 0
        assert rm.prefill_ms > 0
        assert rm.ttft_ms == pytest.approx(rm.queue_ms + rm.prefill_ms)
        assert rm.end_to_end_ms >= rm.ttft_ms


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_compare_scheduler_batch_cli():
    from mini_infra.cli import main

    assert main(["verify", "batch-scheduler", "--max-new-tokens", "4"]) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_compare_schedulers_cli():
    from mini_infra.cli import main

    assert (
        main(
            [
                "verify",
                "schedulers-token-budget",
                "--max-new-tokens",
                "4",
                "--token-budget",
                "64",
                "--block-size",
                "16",
            ]
        )
        == 0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_compare_chunked_prefill_cli():
    from mini_infra.cli import main

    assert (
        main(
            [
                "verify",
                "chunked-prefill",
                "--max-new-tokens",
                "4",
                "--token-budget",
                "32",
                "--block-size",
                "16",
            ]
        )
        == 0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_compare_ragged_batch_cli():
    from mini_infra.cli import main

    assert (
        main(
            [
                "verify",
                "ragged-batch",
                "--max-new-tokens",
                "4",
                "--token-budget",
                "32",
                "--block-size",
                "16",
            ]
        )
        == 0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_compare_prefix_caching_cli(dtype: str):
    from mini_infra.cli import main

    assert (
        main(
            [
                "verify",
                "prefix-caching",
                "--dtype",
                dtype,
                "--max-new-tokens",
                "4",
                "--block-size",
                "16",
            ]
        )
        == 0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_prefix_caching_gpu_parity_across_policies() -> None:
    """真实权重 float32：共享前缀负载在三种 batching policy、并发 1/2 下，prefix caching
    与单请求串行逐 Token 一致。"""
    device = torch.device("cuda")
    model_dir = resolve_model_directory(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    tokenizer = Qwen3Tokenizer(model_dir)
    model_config = ModelConfig.from_pretrained(model_dir, dtype="float32")

    shared = (
        "以下是共同的系统背景：你是一名推理引擎工程师，需要用简洁准确的语言回答关于 KV Cache 的问题。"
        * 3
    )
    questions = [
        "什么是 Prefill？",
        "什么是 Decode？",
        "Paged KV Cache 解决了什么问题？",
        "前缀缓存何时失效？",
    ]
    prompt_tokens = [
        tokenizer.encode_chat_prompt(shared + question) for question in questions
    ]
    budgets = [8, 6, 10, 4]
    requests = make_requests(
        prompt_tokens, budgets, arrival_times_ms=[0.0, 0.0, 2.0, 4.0]
    )
    eos_token_id = tokenizer.eos_token_id or -1

    with WorkerResourcePool() as pool:
        single_opts = GenerationOptions(eos_token_id=eos_token_id, stop_on_eos=False)
        golden_tokens = [
            generate(
                EngineConfig(DenseCacheConfig()),
                model_config,
                device,
                [p_tokens],
                budget,
                options=single_opts,
                resource_pool=pool,
            )
            .sequences[0]
            .token_ids
            for p_tokens, budget in zip(prompt_tokens, budgets)
        ]

        for policy in (
            None,
            TokenBudgetConfig(128),
            ChunkedPrefillConfig(32),
            RaggedBatchConfig(32),
        ):
            for max_running_requests in (1, 2):
                scheduler_config = SchedulerConfig(
                    max_running_requests=max_running_requests
                )
                if policy is not None:
                    scheduler_config = scheduler_config.with_batching_policy(policy)
                result = run_scheduler(
                    EngineConfig(
                        PagedCacheConfig(block_size=16, is_prefix_caching_enabled=True),
                        batching_method=BatchingMethod.CONTINUOUS,
                        scheduler_config=scheduler_config,
                    ),
                    model_config,
                    device,
                    requests,
                    eos_token_id=eos_token_id,
                    stop_on_eos=False,
                    resource_pool=pool,
                )
                label = (
                    f"policy={scheduler_config.batching_policy}, "
                    f"mrr={max_running_requests}"
                )
                assert [s.token_ids for s in result.sequences] == golden_tokens, (
                    f"prefix caching divergence: {label}"
                )
                assert sum(s.prefix_cache_hit_tokens for s in result.sequences) > 0, (
                    f"no prefix cache hit: {label}"
                )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="需要 NVIDIA GPU")
def test_recompute_preemption_gpu_parity() -> None:
    """真实权重 float32：紧缺 physical block 池强迫触发 recompute 抢占（覆盖 prefix
    caching 与 cuda graph）。"""
    device = torch.device("cuda")
    model_dir = resolve_model_directory(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    tokenizer = Qwen3Tokenizer(model_dir)
    model_config = ModelConfig.from_pretrained(model_dir, dtype="float32")

    prompts = [
        "请简要说明为什么 PagedAttention 可以显著减少 KV Cache 显存碎片。",
        "什么是迭代级连续批处理（Continuous Batching）？请用两句话解释。",
        "为什么在显存受限时需要通过 recompute 抢占来保证推理引擎不 OOM？",
        "简述前缀缓存（Prefix Caching）在多轮对话中的作用。",
    ]
    prompt_tokens = [tokenizer.encode(p) for p in prompts]
    budgets = [18, 18, 18, 18]
    requests = make_requests(
        prompt_tokens, budgets, arrival_times_ms=[0.0, 0.0, 0.0, 1.0]
    )
    eos_token_id = tokenizer.eos_token_id or -1
    block_size = 16

    # 单请求最大峰值块数（含 +1 保证单请求放得下，但 3 并发总需求远超该池容量 -> 必触发多
    # 次抢占）
    max_single_req_blocks = max(
        (req.prompt_len + req.max_new_tokens - 1 + block_size - 1) // block_size
        for req in requests
    )
    tight_num_blocks = 1 + max_single_req_blocks + 2

    with WorkerResourcePool() as pool:
        roomy_ref = run_scheduler(
            EngineConfig(
                PagedCacheConfig(block_size=block_size),
                batching_method=BatchingMethod.CONTINUOUS,
                scheduler_config=SchedulerConfig(
                    max_running_requests=3, batching_policy=RaggedBatchConfig(64)
                ),
                attention_backend="flash",
            ),
            model_config,
            device,
            requests,
            eos_token_id=eos_token_id,
            stop_on_eos=False,
            should_capture_first_token_logits=True,
            resource_pool=pool,
        )
        assert roomy_ref.schedule_metrics.num_preemptions == 0
        assert roomy_ref.first_token_logits is not None
        expected_tokens = [s.token_ids for s in roomy_ref.sequences]

        for is_prefix_caching_enabled, cudagraph_mode in (
            (False, "none"),
            (True, "none"),
            (True, "full-decode"),
        ):
            tight = run_scheduler(
                EngineConfig(
                    PagedCacheConfig(
                        block_size=block_size,
                        num_blocks=tight_num_blocks,
                        is_prefix_caching_enabled=is_prefix_caching_enabled,
                    ),
                    batching_method=BatchingMethod.CONTINUOUS,
                    scheduler_config=SchedulerConfig(
                        max_running_requests=3, batching_policy=RaggedBatchConfig(64)
                    ),
                    attention_backend="flash",
                    cudagraph_mode=cudagraph_mode,
                ),
                model_config,
                device,
                requests,
                eos_token_id=eos_token_id,
                stop_on_eos=False,
                should_capture_first_token_logits=True,
                resource_pool=pool,
            )
            label = (
                f"prefix_caching={is_prefix_caching_enabled}, "
                f"cudagraph_mode={cudagraph_mode}"
            )
            assert [s.token_ids for s in tight.sequences] == expected_tokens, (
                f"recompute preemption token mismatch: {label}"
            )
            assert tight.schedule_metrics.num_preemptions > 0, (
                f"expected recompute preemption: {label}"
            )
            assert sorted(
                i for e in tight.events for i in e.admitted_request_ids
            ) == list(range(len(requests)))
            assert tight.first_token_logits is not None
            for got, ref in zip(tight.first_token_logits, roomy_ref.first_token_logits):
                max_err, _ = logits_abs_error(ref, got)
                assert max_err <= FLOAT32_LOGITS_ATOL, (
                    f"first_token_logits diverged under preemption ({label}): "
                    f"max_err={max_err:.3e} > {FLOAT32_LOGITS_ATOL:.1e}"
                )
