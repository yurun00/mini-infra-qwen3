"""历史对照：P/D 相位互斥迭代调度器（prefill-first / token-budget / chunked-prefill）。

归属 ③ core/legacy 历史对照子包（纯 CPU control plane，零 torch 依赖），与现代主干
IterationScheduler（ragged-batch 统一 Token-Budget 混批）解耦，用于保留历史组批策略的
完整可运行性与可对照性。
"""

from collections.abc import Sequence

from mini_infra.config import (
    BatchingMethod,
    ChunkedPrefillConfig,
    DenseCacheConfig,
    EngineConfig,
    PrefillFirstConfig,
    TokenBudgetConfig,
)
from mini_infra.core.block_manager import BaseKVCacheManager
from mini_infra.core.legacy.null_block_manager import NULL_KV_CACHE_MANAGER
from mini_infra.core.request import RequestState, RequestStatus
from mini_infra.core.scheduler import (
    BaseIterationScheduler,
    ScheduledRequest,
    SchedulePhase,
    SchedulerOutput,
)


class PhaseExclusiveIterationScheduler(BaseIterationScheduler):
    """P/D 相位互斥的历史对照调度器：承载 prefill-first / token-budget /
    chunked-prefill。"""

    def __init__(
        self,
        engine_config: EngineConfig,
        max_running_requests: int,
        num_blocks: int | None = None,
    ) -> None:
        policy = engine_config.scheduler_config.batching_policy
        if not isinstance(
            policy, (PrefillFirstConfig, TokenBudgetConfig, ChunkedPrefillConfig)
        ):
            raise TypeError(
                "PhaseExclusiveIterationScheduler 不支持 "
                f"batching_policy: {type(policy).__name__}"
            )
        super().__init__(engine_config, max_running_requests, num_blocks)
        self._last_phase: SchedulePhase | None = None

    def _create_kv_cache_manager(self, num_blocks: int | None) -> BaseKVCacheManager:
        """Dense 路径复用 NULL_KV_CACHE_MANAGER，Paged 路径委托基类创建
        KVCacheManager。"""
        if isinstance(self.engine_config.kv_cache_config, DenseCacheConfig):
            if num_blocks is not None:
                raise ValueError(
                    f"Dense KV Cache 调度器不接受 num_blocks，实际为 {num_blocks}"
                )
            return NULL_KV_CACHE_MANAGER
        return super()._create_kv_cache_manager(num_blocks)

    def reset_run_state(self) -> None:
        super().reset_run_state()
        self._last_phase = None

    def max_step_tokens(self, num_blocks: int, block_size: int) -> int:
        policy = self.scheduler_config.batching_policy
        if isinstance(policy, ChunkedPrefillConfig):
            return policy.token_budget
        return (num_blocks - 1) * block_size

    def schedule(self, clock_ms: float) -> SchedulerOutput | None:
        """单遍执行调度决策、队列转移、batch slot 分配、逻辑块增量分配与 recompute 抢占；
        空闲时返回 None。"""
        policy = self.scheduler_config.batching_policy
        match policy:
            case PrefillFirstConfig():
                output = self._schedule_prefill_first(clock_ms)
            case TokenBudgetConfig(token_budget=token_budget):
                output = self._schedule_token_budget(token_budget, clock_ms)
            case ChunkedPrefillConfig(token_budget=token_budget):
                output = self._schedule_chunked_prefill(token_budget, clock_ms)
            case _:
                raise TypeError(
                    f"PhaseExclusiveIterationScheduler 不支持 batching_policy: {type(policy).__name__}"
                )
        if output is None:
            return None
        self._last_phase = output.phase
        return output

    def _admission_candidates(
        self,
        *,
        reserved_states: Sequence[RequestState] = (),
    ) -> tuple[RequestState, ...]:
        """batching、batch slot 与 KV 显存约束下可入场的 WaitingQueue FCFS 前缀。"""
        is_continuous = self.batching_method is BatchingMethod.CONTINUOUS
        can_admit = (
            self.running_queue.can_admit() if is_continuous else not self.running_queue
        )
        if not can_admit:
            return ()
        candidates = self.waiting_queue.requests[
            : self.running_queue.num_free_batch_slots
        ]
        num_admissible = self.kv_cache_manager.num_admissible(
            candidates,
            reserved_states=reserved_states,
            num_lookahead_tokens=self._num_speculative_tokens,
        )
        return candidates[:num_admissible]

    def _admit_and_allocate(
        self,
        admissions: Sequence[tuple[RequestState, int]],
        clock_ms: float,
        new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]],
    ) -> tuple[list[ScheduledRequest], tuple[int, ...]]:
        """原子接纳 WaitingQueue 前缀候选、引用 prefix cache 命中块并分配首步物理块。

        admissions：按 FCFS 次序排列的 (state, num_scheduled_tokens) 序列；
        先为全部新入场请求引用 computed blocks，再统一 allocate_slots，保证已规划的命中不
        被同批淘汰。
        返回 (items, admitted_request_ids)，其中 admitted_request_ids 仅含首次入场（原状态
        为 WAITING）的请求。
        """
        popped = self.waiting_queue.pop_batch(len(admissions))
        admitted_request_ids = tuple(
            state.request.request_idx
            for state in popped
            if state.status is RequestStatus.WAITING
        )
        admitted = self.running_queue.admit(popped, clock_ms)
        computed_by_batch_slot: dict[int, tuple[int, ...]] = {}
        starts: list[int] = []
        for state in admitted:
            computed = self.kv_cache_manager.get_computed_blocks(state)
            computed_allocated = self.kv_cache_manager.allocate_slots(
                state.request.request_idx,
                0,
                local_computed_blocks=computed,
            )
            assert computed_allocated is not None
            if state.num_preemptions == 0:
                state.initial_prefix_cache_hit_tokens = computed.num_tokens
                self.kv_cache_manager.record_prefix_cache_lookup(
                    state.request.request_idx,
                    state.request.prompt_len,
                    computed.num_tokens,
                )
            state.cache_length = computed.num_tokens
            starts.append(computed.num_tokens)
            if computed.block_ids:
                assert state.batch_slot_idx is not None
                computed_by_batch_slot[state.batch_slot_idx] = computed.block_ids

        items: list[ScheduledRequest] = []
        for (state, num_scheduled_tokens), start in zip(admissions, starts):
            should_sample = start + num_scheduled_tokens == state.num_tokens
            num_lookahead_tokens = (
                self._num_lookahead_tokens(state, num_scheduled_tokens)
                if should_sample
                else 0
            )
            allocated_block_ids = self.kv_cache_manager.allocate_slots(
                state.request.request_idx,
                num_scheduled_tokens,
                num_lookahead_tokens=num_lookahead_tokens,
            )
            if allocated_block_ids is None:
                raise RuntimeError(
                    "入场请求物理块分配失败（num_admissible 容量估算不一致），请增大 num_blocks"
                )
            assert state.batch_slot_idx is not None
            batch_slot_idx = state.batch_slot_idx
            delta_blocks = (
                *computed_by_batch_slot.pop(batch_slot_idx, ()),
                *allocated_block_ids,
            )
            if delta_blocks:
                new_blocks_by_batch_slot.append((batch_slot_idx, delta_blocks))
            items.append(
                ScheduledRequest(
                    state=state,
                    start=start,
                    num_scheduled_tokens=num_scheduled_tokens,
                    should_sample=should_sample,
                )
            )
        return items, admitted_request_ids

    def _schedule_decode(
        self, preempted_ids: list[int] | None = None
    ) -> SchedulerOutput | None:
        """为在途 Decode 请求分配 1 Token 物理块（块不足时尾部驱逐抢占）。"""
        preempted = [] if preempted_ids is None else preempted_ids
        decoding = self.running_queue.decoding_requests
        if not decoding:
            return None
        items: list[ScheduledRequest] = []
        new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]] = []
        protected: set[int] = set()
        for state in decoding:
            result = self._try_schedule_running(
                state,
                1,
                protected=protected,
                preempted_ids=preempted,
                new_blocks_by_batch_slot=new_blocks_by_batch_slot,
            )
            if isinstance(result, ScheduledRequest):
                items.append(result)
        return self._build_output(
            SchedulePhase.DECODE,
            items,
            len(items),
            num_decode_items=len(items),
            new_blocks_by_batch_slot=new_blocks_by_batch_slot,
            preempted_ids=preempted,
        )

    def _schedule_full_prefill(
        self,
        candidates: Sequence[RequestState],
        clock_ms: float,
        *,
        is_oversize_prefill: bool = False,
    ) -> SchedulerOutput:
        """非分块策略（prefill-first / token-budget）的整段 Prefill / 重算入场与分配。"""
        admissions = [
            (
                state,
                state.num_tokens
                - self.kv_cache_manager.get_computed_blocks(state).num_tokens,
            )
            for state in candidates
        ]
        new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]] = []
        items, admitted_request_ids = self._admit_and_allocate(
            admissions, clock_ms, new_blocks_by_batch_slot
        )
        padded_tokens = len(items) * max(item.num_scheduled_tokens for item in items)
        return self._build_output(
            SchedulePhase.PREFILL,
            items,
            padded_tokens,
            admitted_request_ids=admitted_request_ids,
            is_oversize_prefill=is_oversize_prefill,
            new_blocks_by_batch_slot=new_blocks_by_batch_slot,
        )

    def _schedule_prefill_first(self, clock_ms: float) -> SchedulerOutput | None:
        """prefill-first：有可入场请求即整批 Prefill / 重算，否则 Decode。"""
        candidates = self._admission_candidates()
        if candidates:
            return self._schedule_full_prefill(candidates, clock_ms)
        if self.running_queue:
            return self._schedule_decode()
        return None

    def _schedule_token_budget(
        self, token_budget: int, clock_ms: float
    ) -> SchedulerOutput | None:
        """token-budget：padded 软预算截断 + decode protection（P/D 相位互斥）。

        按 FCFS 取 padded Token 数不超过 token_budget 的最长前缀；队头放不下即停，不向后跳
        选。
        无 Chunked Prefill 时长序列无法拆分：若队头请求单独已超预算，则独自放行（oversize
        prefill），
        避免其永久阻塞 FCFS 队列。
        """
        if self.running_queue and self._last_phase is SchedulePhase.PREFILL:
            return self._schedule_decode()
        candidates = self._admission_candidates()
        if candidates:
            num_selected = 0
            max_chunk_len = 0
            for state in candidates:
                rem = (
                    state.num_tokens
                    - self.kv_cache_manager.get_computed_blocks(state).num_tokens
                )
                next_max_chunk_len = max(max_chunk_len, rem)
                if (num_selected + 1) * next_max_chunk_len > token_budget:
                    break
                num_selected += 1
                max_chunk_len = next_max_chunk_len
            if num_selected == 0:
                return self._schedule_full_prefill(
                    candidates[:1], clock_ms, is_oversize_prefill=True
                )
            return self._schedule_full_prefill(candidates[:num_selected], clock_ms)
        if self.running_queue:
            return self._schedule_decode()
        return None

    def _schedule_chunked_prefill(
        self, token_budget: int, clock_ms: float
    ) -> SchedulerOutput | None:
        """chunked-prefill：padded 硬预算切分 chunk + decode protection（P/D 相位互斥）。

        在途未写满请求与新入场请求按 FCFS 共享 token budget：候选数为 n 时每请求 chunk
        上限为 token_budget // n（尾 chunk 可更短），故 padded 成本 n × max(chunk) <=
        token_budget
        恒成立；若在途 chunk 分配触发抢占，则本步禁止新入场（若在途 chunk 全部被驱逐则回落
        至 Decode）。
        """
        if (
            self.running_queue.decoding_requests
            and self._last_phase is SchedulePhase.PREFILL
        ):
            return self._schedule_decode()
        prefilling = self.running_queue.prefilling_requests
        new_candidates = self._admission_candidates(reserved_states=prefilling)
        total_candidates = len(prefilling) + len(new_candidates)
        preempted_ids: list[int] = []
        if total_candidates > 0:
            chunk_cap = token_budget // total_candidates
            items: list[ScheduledRequest] = []
            new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]] = []
            protected: set[int] = set()

            for state in prefilling:
                num_scheduled_tokens = min(
                    state.num_tokens - state.cache_length, chunk_cap
                )
                result = self._try_schedule_running(
                    state,
                    num_scheduled_tokens,
                    protected=protected,
                    preempted_ids=preempted_ids,
                    new_blocks_by_batch_slot=new_blocks_by_batch_slot,
                )
                if isinstance(result, ScheduledRequest):
                    items.append(result)

            admitted_request_ids: tuple[int, ...] = ()
            if not preempted_ids and new_candidates:
                admissions = [
                    (
                        state,
                        min(
                            state.num_tokens
                            - self.kv_cache_manager.get_computed_blocks(state).num_tokens,
                            chunk_cap,
                        ),
                    )
                    for state in new_candidates
                ]
                new_items, admitted_request_ids = self._admit_and_allocate(
                    admissions,
                    clock_ms,
                    new_blocks_by_batch_slot,
                )
                items.extend(new_items)

            if items:
                padded_tokens = len(items) * max(
                    item.num_scheduled_tokens for item in items
                )
                return self._build_output(
                    SchedulePhase.PREFILL,
                    items,
                    padded_tokens,
                    admitted_request_ids=admitted_request_ids,
                    new_blocks_by_batch_slot=new_blocks_by_batch_slot,
                    preempted_ids=preempted_ids,
                )
        # 两种情况落入此处：
        # 1. 无可调度的 Prefill 候选（total_candidates == 0），常规进入 Decode
        #    （preempted_ids 为空）；
        # 2. 在途 Prefill 全部因缺块被驱逐导致 items 为空，携带 preempted_ids 回落至
        #    Decode 推进在途请求释块。
        if self.running_queue.decoding_requests:
            return self._schedule_decode(preempted_ids=preempted_ids)
        return None


__all__ = ["PhaseExclusiveIterationScheduler"]
