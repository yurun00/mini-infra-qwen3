"""Continuous Batching 与固定批次 Scheduler 评测结果领域类型。"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any

from mini_infra.bench._metrics import build_execution_metrics
from mini_infra.bench.cases import (
    CaseKey,
    SyntheticPrompts,
    TextPrompts,
    WorkloadProfile,
)
from mini_infra.bench.efficiency import (
    EfficiencyMetrics,
    HardwarePeakSpecs,
    ModelCostProfile,
)
from mini_infra.bench.slo import SloMetrics, SloTarget
from mini_infra.bench.stats import DistributionStats
from mini_infra.core import collapse_uniform
from mini_infra.engine.metrics import (
    BatchScheduleInfo,
    CudaGraphCaptureProfile,
    ExecutionMetrics,
    MemoryProfile,
    OffloadingMetrics,
    RequestAggregatedMetrics,
    ScheduleEvent,
    ScheduleMetrics,
    SpeculativeMetrics,
    compute_request_aggregated_metrics,
    summarize_repeated_cudagraph_capture_profiles,
    summarize_repeated_kv_cache_profiles,
)
from mini_infra.engine.results import ScheduleResult
from mini_infra.model.config import MODEL_REVISIONS


def _aggregate_request_metrics(
    samples: Sequence[RequestAggregatedMetrics[float]],
) -> RequestAggregatedMetrics[DistributionStats]:
    """将多轮运行的 RequestAggregatedMetrics[float] 样本聚合为 DistributionStats（全量与具
    名组共用）。"""
    return RequestAggregatedMetrics(
        request_count=samples[0].request_count,
        queue_ms_p50=DistributionStats.from_samples([s.queue_ms_p50 for s in samples]),
        queue_ms_p95=DistributionStats.from_samples([s.queue_ms_p95 for s in samples]),
        queue_ms_p99=DistributionStats.from_samples([s.queue_ms_p99 for s in samples]),
        prefill_ms_p50=DistributionStats.from_samples(
            [s.prefill_ms_p50 for s in samples]
        ),
        prefill_ms_p95=DistributionStats.from_samples(
            [s.prefill_ms_p95 for s in samples]
        ),
        prefill_ms_p99=DistributionStats.from_samples(
            [s.prefill_ms_p99 for s in samples]
        ),
        ttft_ms_p50=DistributionStats.from_samples([s.ttft_ms_p50 for s in samples]),
        ttft_ms_p95=DistributionStats.from_samples([s.ttft_ms_p95 for s in samples]),
        ttft_ms_p99=DistributionStats.from_samples([s.ttft_ms_p99 for s in samples]),
        end_to_end_ms_p50=DistributionStats.from_samples(
            [s.end_to_end_ms_p50 for s in samples]
        ),
        end_to_end_ms_p95=DistributionStats.from_samples(
            [s.end_to_end_ms_p95 for s in samples]
        ),
        end_to_end_ms_p99=DistributionStats.from_samples(
            [s.end_to_end_ms_p99 for s in samples]
        ),
        decode_tpot_ms_p50=DistributionStats.from_samples(
            [s.decode_tpot_ms_p50 for s in samples]
        ),
        decode_tpot_ms_p95=DistributionStats.from_samples(
            [s.decode_tpot_ms_p95 for s in samples]
        ),
        decode_tpot_ms_p99=DistributionStats.from_samples(
            [s.decode_tpot_ms_p99 for s in samples]
        ),
        itl_ms_p50=DistributionStats.from_samples([s.itl_ms_p50 for s in samples]),
        itl_ms_p95=DistributionStats.from_samples([s.itl_ms_p95 for s in samples]),
        itl_ms_p99=DistributionStats.from_samples([s.itl_ms_p99 for s in samples]),
        itl_ms_max=DistributionStats.from_samples([s.itl_ms_max for s in samples]),
        num_computed_prompt_tokens=DistributionStats.from_samples(
            [s.num_computed_prompt_tokens for s in samples]
        ),
    )


def _aggregate_speculative_metrics(
    samples: Sequence[SpeculativeMetrics[float]],
) -> SpeculativeMetrics[DistributionStats]:
    """将多轮运行的 SpeculativeMetrics[float] 样本聚合为
    SpeculativeMetrics[DistributionStats]（全部计数、步数、比率与耗时保留分布，池占用取
    峰值）。"""
    k = samples[0].num_speculative_tokens
    if any(s.num_speculative_tokens != k for s in samples):
        raise ValueError("所有 repeat 的 num_speculative_tokens 必须一致")
    return SpeculativeMetrics(
        num_speculative_tokens=k,
        num_request_verify_events=DistributionStats.from_samples(
            [s.num_request_verify_events for s in samples]
        ),
        num_proposed_tokens=DistributionStats.from_samples(
            [s.num_proposed_tokens for s in samples]
        ),
        num_accepted_tokens=DistributionStats.from_samples(
            [s.num_accepted_tokens for s in samples]
        ),
        acceptance_rate=DistributionStats.from_samples(
            [s.acceptance_rate for s in samples]
        ),
        all_accepted_rate=DistributionStats.from_samples(
            [s.all_accepted_rate for s in samples]
        ),
        mean_accepted_tokens_per_round=DistributionStats.from_samples(
            [s.mean_accepted_tokens_per_round for s in samples]
        ),
        mean_acceptance_length=DistributionStats.from_samples(
            [s.mean_acceptance_length for s in samples]
        ),
        num_accepted_tokens_per_pos=tuple(
            DistributionStats.from_samples(
                [s.num_accepted_tokens_per_pos[pos] for s in samples]
            )
            for pos in range(k)
        ),
        num_proposed_tokens_per_pos=tuple(
            DistributionStats.from_samples(
                [s.num_proposed_tokens_per_pos[pos] for s in samples]
            )
            for pos in range(k)
        ),
        acceptance_rate_per_pos=tuple(
            DistributionStats.from_samples(
                [s.acceptance_rate_per_pos[pos] for s in samples]
            )
            for pos in range(k)
        ),
        num_draft_forward_steps=DistributionStats.from_samples(
            [s.num_draft_forward_steps for s in samples]
        ),
        num_target_verify_steps=DistributionStats.from_samples(
            [s.num_target_verify_steps for s in samples]
        ),
        draft_model_ms=DistributionStats.from_samples(
            [s.draft_model_ms for s in samples]
        ),
        draft_prepare_ms=DistributionStats.from_samples(
            [s.draft_prepare_ms for s in samples]
        ),
        draft_kv_cache_pool_bytes=max(s.draft_kv_cache_pool_bytes for s in samples),
    )


def _aggregate_offloading_metrics(
    samples: Sequence[OffloadingMetrics[float]],
) -> OffloadingMetrics[DistributionStats]:
    """将多轮运行的 OffloadingMetrics[float] 样本聚合为
    OffloadingMetrics[DistributionStats]。"""
    first = samples[0]
    first_static = (
        first.num_cpu_blocks,
        first.cpu_pool_bytes,
        first.is_cpu_pinned,
        first.transfer_backend,
    )
    if any(
        (s.num_cpu_blocks, s.cpu_pool_bytes, s.is_cpu_pinned, s.transfer_backend)
        != first_static
        for s in samples[1:]
    ):
        raise ValueError("所有 repeat 的 cpu offload pool 静态配置与传输后端必须一致")
    return OffloadingMetrics(
        num_cpu_blocks=first.num_cpu_blocks,
        cpu_pool_bytes=first.cpu_pool_bytes,
        is_cpu_pinned=first.is_cpu_pinned,
        transfer_backend=first.transfer_backend,
        peak_used_cpu_blocks=DistributionStats.from_samples(
            [s.peak_used_cpu_blocks for s in samples]
        ),
        initial_offload_hit_tokens=DistributionStats.from_samples(
            [s.initial_offload_hit_tokens for s in samples]
        ),
        offload_hit_rate=DistributionStats.from_samples(
            [s.offload_hit_rate for s in samples]
        ),
        num_stored_blocks=DistributionStats.from_samples(
            [s.num_stored_blocks for s in samples]
        ),
        num_loaded_blocks=DistributionStats.from_samples(
            [s.num_loaded_blocks for s in samples]
        ),
        num_sync_load_jobs=DistributionStats.from_samples(
            [s.num_sync_load_jobs for s in samples]
        ),
        num_async_load_jobs=DistributionStats.from_samples(
            [s.num_async_load_jobs for s in samples]
        ),
        num_async_store_jobs=DistributionStats.from_samples(
            [s.num_async_store_jobs for s in samples]
        ),
        num_evicted_cpu_blocks=DistributionStats.from_samples(
            [s.num_evicted_cpu_blocks for s in samples]
        ),
        num_skipped_store_blocks=DistributionStats.from_samples(
            [s.num_skipped_store_blocks for s in samples]
        ),
        store_bytes=DistributionStats.from_samples([s.store_bytes for s in samples]),
        load_bytes=DistributionStats.from_samples([s.load_bytes for s in samples]),
        store_transfer_ms=DistributionStats.from_samples(
            [s.store_transfer_ms for s in samples]
        ),
        load_transfer_ms=DistributionStats.from_samples(
            [s.load_transfer_ms for s in samples]
        ),
        store_gb_per_s=DistributionStats.from_samples(
            [s.store_gb_per_s for s in samples]
        ),
        load_gb_per_s=DistributionStats.from_samples([s.load_gb_per_s for s in samples]),
        transfer_wait_ms=DistributionStats.from_samples(
            [s.transfer_wait_ms for s in samples]
        ),
        num_overlapped_steps=DistributionStats.from_samples(
            [s.num_overlapped_steps for s in samples]
        ),
    )


@dataclass(frozen=True)
class SchedulerCaseResult:
    """单个 Scheduler 用例在多轮 repeat 测量下的汇总结果。

    以 CaseKey 作为全局唯一身份键，不再保留非正交的 case_id。
    """

    key: CaseKey
    workload_profile: WorkloadProfile
    metrics: ExecutionMetrics[DistributionStats]
    schedule_metrics: ScheduleMetrics[DistributionStats]
    memory: MemoryProfile
    prompt_lens: tuple[int, ...] = ()
    repeats: int = 1
    warmup: int = 0
    packing: BatchScheduleInfo[DistributionStats] | None = None
    efficiency: EfficiencyMetrics | None = None
    repeat_samples: list[dict[str, Any]] = field(default_factory=list)
    sample_events: list[ScheduleEvent] = field(default_factory=list)
    group_metrics: dict[str, RequestAggregatedMetrics[DistributionStats]] = field(
        default_factory=dict
    )
    cudagraph_capture_profile: CudaGraphCaptureProfile | None = None
    speculative_metrics: SpeculativeMetrics[DistributionStats] | None = None
    offloading_metrics: OffloadingMetrics[DistributionStats] | None = None
    slo_metrics: SloMetrics | None = None
    scale: str | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.prompt_lens:
            if isinstance(self.workload_profile.prompt_source, SyntheticPrompts):
                object.__setattr__(
                    self,
                    "prompt_lens",
                    self.workload_profile.prompt_source.prompt_lens,
                )
            else:
                raise ValueError(
                    "TextPrompts 用例构造 SchedulerCaseResult 必须提供实测 prompt_lens"
                )
        elif len(self.prompt_lens) != self.workload_profile.num_total_requests:
            raise ValueError(
                f"prompt_lens 长度 ({len(self.prompt_lens)}) 与 "
                f"num_total_requests ({self.workload_profile.num_total_requests}) 不一致"
            )

    def format_summary(self) -> str:
        """格式化单用例的延迟/吞吐/slot_utilization 摘要行（与 lockstep 对齐）。"""
        cache_frac = self.schedule_metrics.cache_management_fraction.mean
        cache_info = f" | cache {cache_frac * 100:.1f}%" if cache_frac > 0 else ""
        slot_util = (
            self.packing.slot_utilization.mean if self.packing is not None else 0.0
        )
        pool_info = (
            f" | pool {self.memory.kv_cache.peak_kv_cache_pool_mb:.1f} MB"
            if self.memory.kv_cache.peak_kv_cache_pool_mb > 0
            else ""
        )
        return (
            f"  {self.key.abbreviated_display_name:<32}: makespan {self.schedule_metrics.makespan_ms.mean:.2f} ms | "
            f"{self.metrics.throughput_tok_s.mean:.1f} tok/s | "
            f"{self.metrics.throughput_req_s.mean:.2f} req/s | "
            f"slot_util {slot_util * 100:.1f}% | "
            f"ttft_p95 {self.schedule_metrics.ttft_ms_p95.mean:.2f} ms | "
            f"itl_p95 {self.schedule_metrics.itl_ms_p95.mean:.2f} ms"
            f"{cache_info}{pool_info}{self._format_token_budget_info()}"
            f"{self._format_prefix_caching_info()}{self._format_cudagraph_info()}"
            f"{self._format_speculative_info()}{self._format_offloading_info()}"
            f"{self._format_slo_info()}{self._format_group_info()}"
        )

    def _format_offloading_info(self) -> str:
        """启用 KV Cache Offloading 的用例追加 L2 命中率、回载块数与重叠步数摘要。"""
        om = self.offloading_metrics
        if om is None:
            return ""
        return (
            f" | l2_hit {om.offload_hit_rate.mean * 100:.1f}%"
            f" | loaded {om.num_loaded_blocks.mean:.0f} blk"
            f" | overlap {om.num_overlapped_steps.mean:.0f}"
        )

    def _format_slo_info(self) -> str:
        """配置 SLO 目标的用例追加达标率与 Goodput 摘要。"""
        sm = self.slo_metrics
        if sm is None:
            return ""
        return (
            f" | slo_att {sm.attainment_rate.mean * 100:.1f}%"
            f" | goodput {sm.goodput_tok_s.mean:.1f} tok/s"
        )

    def _format_speculative_info(self) -> str:
        """启用 speculative decoding 的用例追加 TPOT、接受率与 Draft 耗时摘要。"""
        sm = self.speculative_metrics
        if sm is None:
            return ""
        return (
            f" | tpot_p50 {self.schedule_metrics.decode_tpot_ms_p50.mean:.2f} ms"
            f" | acc {sm.acceptance_rate.mean * 100:.1f}%"
            f" | mean_len {sm.mean_acceptance_length.mean:.2f}"
            f" | draft {sm.draft_model_ms.mean:.2f} ms"
        )

    def _format_cudagraph_info(self) -> str:
        """启用 CUDA Graph 的用例追加录制耗时摘要。"""
        if self.cudagraph_capture_profile is None:
            return ""
        return f" | capture {self.cudagraph_capture_profile.capture_ms:.1f} ms"

    def _format_prefix_caching_info(self) -> str:
        """开启 prefix caching 的用例追加实际计算 Prompt Token 数与命中率。"""
        paged = self.memory.kv_cache.paged_cache
        if not self.key.prefix_caching or paged is None:
            return ""
        sm = self.schedule_metrics
        return (
            f" | computed_prompt {sm.num_computed_prompt_tokens.mean:.0f}"
            f" | prefix_hit {paged.prefix_cache_hit_rate * 100:.1f}%"
        )

    def _format_group_info(self) -> str:
        """含具名请求组时追加各组 prefill_ms_p50 摘要。"""
        if not self.group_metrics:
            return ""
        return "".join(
            f" | {name}_pf_p50 {gm.prefill_ms_p50.mean:.2f} ms"
            for name, gm in self.group_metrics.items()
        )

    def _format_token_budget_info(self) -> str:
        """带 token_budget 的用例追加预算、最长连续 Prefill 步数、oversize prefill 次数与
        最长 Prefill 步耗时。"""
        if self.key.token_budget is None:
            return ""
        sm = self.schedule_metrics
        return (
            f" | budget {self.key.token_budget}"
            f" | max_pf_streak {sm.max_consecutive_prefill_steps.median:.0f}"
            f" | oversize {sm.num_oversize_prefill_steps.median:.0f}"
            f" | max_pf_step {sm.max_prefill_step_ms.median:.2f} ms"
        )

    def to_record_dict(self) -> dict[str, Any]:
        """导出为与 BaseCaseRecord / SchedulerCaseRecord 完全对齐的标准字典结构。"""
        pl = collapse_uniform(self.prompt_lens)
        mn = collapse_uniform(self.workload_profile.output_budgets)
        rec: dict[str, Any] = {
            "workload_id": self.key.workload_id,
            "engine_config": str(self.key.engine_config),
            "num_total_requests": self.workload_profile.num_total_requests,
            "prompt_len": list(pl) if isinstance(pl, tuple) else pl,
            "max_new_tokens": list(mn) if isinstance(mn, tuple) else mn,
            "repeats": self.repeats,
            "warmup": self.warmup,
            "max_running_requests": self.key.max_running_requests,
            "arrival_times_ms": list(self.workload_profile.arrival_ms),
            "e2e_wall_ms": self.metrics.e2e_wall_ms.to_dict(),
            "e2e_model_ms": self.metrics.e2e_model_ms.to_dict(),
            "throughput_tok_s": self.metrics.throughput_tok_s.to_dict(),
            "throughput_req_s": self.metrics.throughput_req_s.to_dict(),
            "gpu_time_ratio": (
                self.metrics.gpu_time_ratio.to_dict()
                if self.metrics.gpu_time_ratio is not None
                else None
            ),
            "effective_prompt_tok_s": self.metrics.effective_prompt_tok_s.to_dict(),
            "padded_prompt_tok_s": self.metrics.padded_prompt_tok_s.to_dict(),
            "total_throughput_tok_s": self.metrics.total_throughput_tok_s.to_dict(),
            "memory": self.memory.to_dict(),
            "schedule": self.schedule_metrics.to_dict(),
            "repeat_samples": self.repeat_samples,
            "sample_event_trace": [
                {
                    **asdict(e),
                    "phase": str(e.phase),
                    "cudagraph_mode": e.cudagraph_mode.value,
                }
                for e in self.sample_events
            ],
        }
        if isinstance(self.workload_profile.prompt_source, TextPrompts):
            rec["prompts"] = list(self.workload_profile.prompt_source.prompts)
        if self.key.block_size is not None:
            rec["paged_cache_config"] = {
                "block_size": self.key.block_size,
                "num_blocks": self.key.num_blocks,
            }
            if self.key.prefix_caching:
                rec["paged_cache_config"]["prefix_caching"] = True
        if self.key.num_speculative_tokens is not None:
            spec_cfg: dict[str, Any] = {
                "num_speculative_tokens": self.key.num_speculative_tokens,
            }
            if self.key.draft_model is not None:
                spec_cfg["draft_model"] = self.key.draft_model
                resolved_draft_revision = (
                    self.key.draft_revision
                    if self.key.draft_revision is not None
                    else MODEL_REVISIONS.get(self.key.draft_model)
                )
                if resolved_draft_revision is not None:
                    spec_cfg["draft_revision"] = resolved_draft_revision
            rec["speculative_config"] = spec_cfg
        if self.cudagraph_capture_profile is not None:
            rec["cudagraph_capture_profile"] = self.cudagraph_capture_profile.to_dict()
        if self.speculative_metrics is not None:
            rec["speculative_metrics"] = self.speculative_metrics.to_dict()
        offloading_cfg = self.key.engine_config.kv_offloading_config
        if offloading_cfg is not None:
            rec["kv_offloading_config"] = {
                "num_cpu_blocks": offloading_cfg.num_cpu_blocks,
                "sync_load_max_blocks": offloading_cfg.sync_load_max_blocks,
                "eviction_policy": offloading_cfg.eviction_policy,
            }
        if self.offloading_metrics is not None:
            rec["offloading_metrics"] = self.offloading_metrics.to_dict()
        if self.slo_metrics is not None:
            rec["slo_metrics"] = self.slo_metrics.to_dict()
        if self.group_metrics:
            rec["group_metrics"] = {
                name: gm.to_dict() for name, gm in self.group_metrics.items()
            }
        if self.scale is not None:
            rec["scale"] = self.scale
        if self.seed is not None:
            rec["seed"] = self.seed
        if self.packing is not None:
            rec["packing"] = self.packing.to_dict()
        if self.efficiency is not None:
            rec["efficiency"] = self.efficiency.to_dict()
        return rec

    @classmethod
    def from_runs(
        cls,
        case_key: CaseKey,
        workload_profile: WorkloadProfile,
        runs: Sequence[ScheduleResult],
        *,
        warmup: int = 0,
        cost: ModelCostProfile | None = None,
        peaks: HardwarePeakSpecs | None = None,
        slo: SloTarget | None = None,
        scale: str | None = None,
        seed: int | None = None,
    ) -> "SchedulerCaseResult":
        """把具有相同 CaseKey 与负载规格的多轮运行聚合为一个 SchedulerCaseResult。"""
        if not runs:
            raise ValueError("runs 不能为空")

        first_run = runs[0]
        first_signature = _extract_measured_signature(first_run)
        measured_prompt_lens, measured_output_budgets, measured_arrivals = first_signature
        if any(_extract_measured_signature(r) != first_signature for r in runs[1:]):
            raise ValueError(
                "SchedulerCaseResult.from_runs 中的所有 run 必须具有相同的负载规格"
            )
        is_common_matched = (
            workload_profile.workload_id,
            workload_profile.num_total_requests,
            workload_profile.output_budgets,
            workload_profile.arrival_ms,
        ) == (
            case_key.workload_id,
            len(measured_prompt_lens),
            measured_output_budgets,
            measured_arrivals,
        )
        is_prompt_lens_matched = (
            not isinstance(workload_profile.prompt_source, SyntheticPrompts)
            or workload_profile.prompt_source.prompt_lens == measured_prompt_lens
        )
        if not (is_common_matched and is_prompt_lens_matched):
            raise ValueError(
                "SchedulerCaseResult.from_runs 传入的 workload_profile 与实测请求规格不一致"
            )

        repeat_samples = [
            {
                "makespan_ms": r.schedule_metrics.makespan_ms,
                "e2e_model_ms": r.metrics.e2e_model_ms,
                "throughput_req_s": r.metrics.throughput_req_s,
                "throughput_tok_s": r.metrics.throughput_tok_s,
                "slot_utilization": (
                    r.batch_info.slot_utilization if r.batch_info is not None else 0.0
                ),
                "prefill_ms_p50": r.schedule_metrics.prefill_ms_p50,
                "ttft_ms_p95": r.schedule_metrics.ttft_ms_p95,
                "decode_tpot_ms_p50": r.schedule_metrics.decode_tpot_ms_p50,
                "itl_ms_p95": r.schedule_metrics.itl_ms_p95,
                "cache_management_fraction": r.schedule_metrics.cache_management_fraction,
                "peak_allocated_mb": r.memory.peak_allocated_mb,
            }
            for r in runs
        ]

        mib = 1024**2
        worst_mem = max(runs, key=lambda r: r.memory.peak_allocated_mb).memory
        weights_mb = cost.weight_bytes / mib if cost is not None else worst_mem.weights_mb
        case_memory = replace(
            worst_mem,
            weights_mb=weights_mb,
            peak_allocated_mb=max(r.memory.peak_allocated_mb for r in runs),
            peak_reserved_mb=max(r.memory.peak_reserved_mb for r in runs),
            kv_cache=summarize_repeated_kv_cache_profiles(
                [r.memory.kv_cache for r in runs]
            ),
        )

        exec_dist = build_execution_metrics([r.metrics for r in runs])
        req_agg_dist = _aggregate_request_metrics([r.schedule_metrics for r in runs])
        req_agg_kwargs = {
            f.name: getattr(req_agg_dist, f.name)
            for f in fields(RequestAggregatedMetrics)
        }
        cg_pad_eff_samples = [
            r.schedule_metrics.cudagraph_padding_efficiency
            for r in runs
            if r.schedule_metrics.cudagraph_padding_efficiency is not None
        ]
        decode_splits_samples = [
            r.schedule_metrics.mean_decode_num_splits
            for r in runs
            if r.schedule_metrics.mean_decode_num_splits is not None
        ]
        sched_dist: ScheduleMetrics[DistributionStats] = ScheduleMetrics(
            **req_agg_kwargs,
            max_running_requests=first_run.schedule_metrics.max_running_requests,
            makespan_ms=DistributionStats.from_samples(
                [r.schedule_metrics.makespan_ms for r in runs]
            ),
            busy_ms=DistributionStats.from_samples(
                [r.schedule_metrics.busy_ms for r in runs]
            ),
            cache_management_ms=DistributionStats.from_samples(
                [r.schedule_metrics.cache_management_ms for r in runs]
            ),
            cache_management_fraction=DistributionStats.from_samples(
                [r.schedule_metrics.cache_management_fraction for r in runs]
            ),
            scheduler_ms=DistributionStats.from_samples(
                [r.schedule_metrics.scheduler_ms for r in runs]
            ),
            num_prefill_steps=DistributionStats.from_samples(
                [r.schedule_metrics.num_prefill_steps for r in runs]
            ),
            num_decode_steps=DistributionStats.from_samples(
                [r.schedule_metrics.num_decode_steps for r in runs]
            ),
            num_mixed_steps=DistributionStats.from_samples(
                [r.schedule_metrics.num_mixed_steps for r in runs]
            ),
            max_consecutive_prefill_steps=DistributionStats.from_samples(
                [r.schedule_metrics.max_consecutive_prefill_steps for r in runs]
            ),
            num_oversize_prefill_steps=DistributionStats.from_samples(
                [r.schedule_metrics.num_oversize_prefill_steps for r in runs]
            ),
            num_prefill_chunks=DistributionStats.from_samples(
                [r.schedule_metrics.num_prefill_chunks for r in runs]
            ),
            max_prefill_step_tokens=DistributionStats.from_samples(
                [r.schedule_metrics.max_prefill_step_tokens for r in runs]
            ),
            mean_prefill_step_tokens=DistributionStats.from_samples(
                [r.schedule_metrics.mean_prefill_step_tokens for r in runs]
            ),
            max_prefill_step_ms=DistributionStats.from_samples(
                [r.schedule_metrics.max_prefill_step_ms for r in runs]
            ),
            mean_decode_step_ms=DistributionStats.from_samples(
                [r.schedule_metrics.mean_decode_step_ms for r in runs]
            ),
            mean_mixed_step_ms=DistributionStats.from_samples(
                [r.schedule_metrics.mean_mixed_step_ms for r in runs]
            ),
            host_submit_ms=DistributionStats.from_samples(
                [r.schedule_metrics.host_submit_ms for r in runs]
            ),
            mean_decode_host_submit_ms=DistributionStats.from_samples(
                [r.schedule_metrics.mean_decode_host_submit_ms for r in runs]
            ),
            mean_mixed_host_submit_ms=DistributionStats.from_samples(
                [r.schedule_metrics.mean_mixed_host_submit_ms for r in runs]
            ),
            num_preemptions=DistributionStats.from_samples(
                [r.schedule_metrics.num_preemptions for r in runs]
            ),
            num_recomputed_tokens=DistributionStats.from_samples(
                [r.schedule_metrics.num_recomputed_tokens for r in runs]
            ),
            num_full_cudagraph_steps=DistributionStats.from_samples(
                [r.schedule_metrics.num_full_cudagraph_steps for r in runs]
            ),
            num_piecewise_cudagraph_steps=DistributionStats.from_samples(
                [r.schedule_metrics.num_piecewise_cudagraph_steps for r in runs]
            ),
            num_eager_steps=DistributionStats.from_samples(
                [r.schedule_metrics.num_eager_steps for r in runs]
            ),
            num_split_kv_decode_steps=DistributionStats.from_samples(
                [r.schedule_metrics.num_split_kv_decode_steps for r in runs]
            ),
            cudagraph_padding_efficiency=(
                DistributionStats.from_samples(cg_pad_eff_samples)
                if cg_pad_eff_samples
                else None
            ),
            mean_decode_num_splits=(
                DistributionStats.from_samples(decode_splits_samples)
                if decode_splits_samples
                else None
            ),
        )

        batch_infos = [r.batch_info for r in runs if r.batch_info is not None]
        packing: BatchScheduleInfo[DistributionStats] | None = None
        if batch_infos:
            cap_vals = [
                b.running_capacity_utilization
                for b in batch_infos
                if b.running_capacity_utilization is not None
            ]
            packing = BatchScheduleInfo(
                padding_efficiency=DistributionStats.from_samples(
                    [b.padding_efficiency for b in batch_infos]
                ),
                slot_utilization=DistributionStats.from_samples(
                    [b.slot_utilization for b in batch_infos]
                ),
                running_capacity_utilization=DistributionStats.from_samples(cap_vals)
                if cap_vals
                else None,
            )

        group_metrics = {
            rg.name: _aggregate_request_metrics(
                [
                    compute_request_aggregated_metrics(
                        r.request_metrics[rg.start : rg.end],
                        r.sequences[rg.start : rg.end],
                    )
                    for r in runs
                ]
            )
            for rg in workload_profile.request_groups
        }

        cudagraph_capture_profile = summarize_repeated_cudagraph_capture_profiles(
            [
                r.cudagraph_capture_profile
                for r in runs
                if r.cudagraph_capture_profile is not None
            ]
        )

        spec_samples = [
            r.speculative_metrics for r in runs if r.speculative_metrics is not None
        ]
        if spec_samples and len(spec_samples) != len(runs):
            raise ValueError(
                "SchedulerCaseResult.from_runs 中的 speculative_metrics 必须全部存在或全部为 None"
            )
        speculative_metrics = (
            _aggregate_speculative_metrics(spec_samples) if spec_samples else None
        )

        offload_samples = [
            r.offloading_metrics for r in runs if r.offloading_metrics is not None
        ]
        if offload_samples and len(offload_samples) != len(runs):
            raise ValueError(
                "SchedulerCaseResult.from_runs 中的 offloading_metrics 必须全部存在或全部为 None"
            )
        offloading_metrics = (
            _aggregate_offloading_metrics(offload_samples) if offload_samples else None
        )

        eff = (
            EfficiencyMetrics.compute_for_schedule(cost, peaks, runs)
            if cost is not None and peaks is not None
            else None
        )
        slo_metrics = SloMetrics.from_runs(slo, runs) if slo is not None else None

        return cls(
            key=case_key,
            workload_profile=workload_profile,
            metrics=exec_dist,
            schedule_metrics=sched_dist,
            memory=case_memory,
            prompt_lens=measured_prompt_lens,
            repeats=len(runs),
            warmup=warmup,
            packing=packing,
            efficiency=eff,
            repeat_samples=repeat_samples,
            sample_events=list(runs[0].events),
            group_metrics=group_metrics,
            cudagraph_capture_profile=cudagraph_capture_profile,
            speculative_metrics=speculative_metrics,
            offloading_metrics=offloading_metrics,
            slo_metrics=slo_metrics,
            scale=scale,
            seed=seed,
        )


def _extract_measured_signature(
    res: ScheduleResult,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[float, ...]]:
    """从单次调度结果提取实测 (prompt_lens, output_budgets, arrival_ms) 签名。"""
    return (
        tuple(s.prompt_len for s in res.sequences),
        tuple(r.num_output_tokens for r in res.request_metrics),
        tuple(r.arrival_ms for r in res.request_metrics),
    )


__all__ = [
    "SchedulerCaseResult",
]
