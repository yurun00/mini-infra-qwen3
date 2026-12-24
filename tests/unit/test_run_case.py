"""run_case.py 广播规则与单用例执行测试（CPU 可运行）。"""

import pytest
import torch

from mini_infra.bench.cases import BenchmarkCase, WorkloadProfile
from mini_infra.bench.lockstep.run_case import (
    broadcast_case_lengths,
    run_case,
    run_case_once,
)
from mini_infra.core import NoCacheConfig, Request
from mini_infra.engine import EngineConfig
from mini_infra.verification.smoke import build_tiny_model


def test_broadcast_case_lengths_scalars():
    bs, pl, mnt = broadcast_case_lengths([32], [16])
    assert bs == 1
    assert pl == 32
    assert mnt == 16


def test_broadcast_case_lengths_scalar_broadcast_with_explicit_batch_size():
    bs, pl, mnt = broadcast_case_lengths([128], [32], batch_size=4)
    assert bs == 4
    assert pl == 128
    assert mnt == 32


def test_broadcast_case_lengths_variable_prompt_inferred_batch_size():
    bs, pl, mnt = broadcast_case_lengths([16, 32, 64, 128], [32])
    assert bs == 4
    assert pl == (16, 32, 64, 128)
    assert mnt == 32


def test_broadcast_case_lengths_variable_output_inferred_batch_size():
    bs, pl, mnt = broadcast_case_lengths([128], [8, 16, 32, 64])
    assert bs == 4
    assert pl == 128
    assert mnt == (8, 16, 32, 64)


def test_broadcast_case_lengths_both_variable_inferred_batch_size():
    bs, pl, mnt = broadcast_case_lengths([16, 32], [8, 16])
    assert bs == 2
    assert pl == (16, 32)
    assert mnt == (8, 16)


def test_broadcast_case_lengths_shape_mismatches():
    # prompt 与 output 长度不相等且均 > 1
    with pytest.raises(ValueError, match="不匹配"):
        broadcast_case_lengths([16, 32], [8, 16, 32])

    # 与显式 batch_size 不匹配
    with pytest.raises(ValueError, match="既不为 1，也不等于指定的 batch_size"):
        broadcast_case_lengths([16, 32], [8], batch_size=3)

    with pytest.raises(ValueError, match="既不为 1，也不等于指定的 batch_size"):
        broadcast_case_lengths([16], [8, 16], batch_size=3)

    # 长度非法
    with pytest.raises(ValueError):
        broadcast_case_lengths([], [8])

    with pytest.raises(ValueError):
        broadcast_case_lengths([16], [1])  # max_new_tokens 至少为 2


def test_parse_args_run_case():
    from mini_infra.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        [
            "bench",
            "lockstep",
            "case",
            "--tag",
            "dev",
            "--prompt-lens",
            "32",
            "--max-new-tokens",
            "16",
        ]
    )
    assert args.tag == "dev"
    assert args.kv_cache is True
    assert args.prompt_lens == [32]
    assert args.max_new_tokens == [16]
    assert args.batch_size is None
    assert args.warmup == 3
    assert args.repeats == 10


def test_run_case_on_cpu(tiny_model_config):
    model = build_tiny_model()

    # 1. 单用例标量执行
    req1 = Request(
        request_idx=0, token_ids=[1, 2, 3, 4], max_new_tokens=2, arrival_ms=0.0
    )
    case_scalar = BenchmarkCase(
        profile=WorkloadProfile.from_requests("s1", (req1,)),
        kv_cache_config=NoCacheConfig(),
        engine="lockstep",
    )

    # 验证 run_case_once
    once_res = run_case_once(
        model, torch.device("cpu"), case_scalar, model_config=tiny_model_config
    )
    assert once_res.metrics.throughput_tok_s > 0

    # 验证 run_case_once 对非 Lockstep 配置快速失败（跑模型前报错）
    from mini_infra.core import PagedCacheConfig
    from mini_infra.engine import BatchingMethod

    bad_case = BenchmarkCase(
        profile=WorkloadProfile.from_requests("bad", (req1,)),
        batching_method=BatchingMethod.CONTINUOUS,
        kv_cache_config=PagedCacheConfig(block_size=4, num_blocks=8),
        engine="scheduler",
    )
    with pytest.raises(ValueError, match="Lockstep 评测不支持调度引擎配置"):
        run_case_once(
            model, torch.device("cpu"), bad_case, model_config=tiny_model_config
        )

    res_scalar = run_case(
        model=model,
        device=torch.device("cpu"),
        case=case_scalar,
        warmup=0,
        repeats=1,
        model_config=tiny_model_config,
    )
    assert res_scalar.key.engine_config == EngineConfig()
    assert isinstance(res_scalar.workload, WorkloadProfile)
    assert res_scalar.workload.num_total_requests == 1
    assert res_scalar.workload.prompt_lens == (4,)
    assert res_scalar.workload.output_budgets == (2,)
    assert res_scalar.metrics.throughput_tok_s.median > 0
    assert res_scalar.metrics.throughput_req_s.median > 0
    rec_scalar = res_scalar.to_record_dict()
    assert rec_scalar["num_total_requests"] == 1
    assert rec_scalar["prompt_len"] == 4
    assert rec_scalar["max_new_tokens"] == 2

    # 2. 变长 prompt 执行
    r1 = Request(request_idx=0, token_ids=[1, 2], max_new_tokens=2, arrival_ms=0.0)
    r2 = Request(request_idx=1, token_ids=[3, 4, 5, 6], max_new_tokens=2, arrival_ms=0.0)
    case_var = BenchmarkCase(
        profile=WorkloadProfile.from_requests("v1", (r1, r2)),
        kv_cache_config=NoCacheConfig(),
        engine="lockstep",
    )
    res_var = run_case(
        model=model,
        device=torch.device("cpu"),
        case=case_var,
        warmup=0,
        repeats=1,
        model_config=tiny_model_config,
    )
    assert res_var.key.engine_config == EngineConfig()
    assert res_var.workload.num_total_requests == 2
    assert res_var.workload.prompt_lens == (2, 4)
    assert res_var.workload.output_budgets == (2, 2)
    rec_var = res_var.to_record_dict()
    assert rec_var["num_total_requests"] == 2
    assert rec_var["prompt_len"] == [2, 4]
    assert rec_var["max_new_tokens"] == 2
