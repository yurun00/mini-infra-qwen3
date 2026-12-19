"""三级调度队列（ArrivalQueue -> WaitingQueue -> RunningQueue）、入场退场管理与迭代级
Scheduler。

本模块只负责调度状态机的纯逻辑转移，不执行模型前向，也不管理物理显存：
- ArrivalQueue：外部到达流（arrival_ms > clock_ms 的未来请求，按到达时间排序）；
- WaitingQueue：已到达但未分配 batch slot 的就绪等待队列（RequestStatus.WAITING /
  PREEMPTED）；
- RunningQueue：已分配 batch slot 并在计算中的活跃队列（RequestStatus.RUNNING，batch slot
  池上限为 capacity），
  含 Prompt 尚未写满 KV Cache 的 chunked prefill 请求；
- IterationScheduler：按 SchedulerConfig 的 batching policy（prefill-first / token-budget
  / chunked-prefill / ragged-batch）
  逐步产出 SchedulerOutput。

正交调度维度演进路线（详见 `core/types.py`）：
1. `queue_policy`（排队序）：当前固定为 FCFS；TODO 支持 `priority`（优先级）与 `srtf`（最
   短剩余时间优先）。
2. `batching_policy`（单步组批与阶段准入）：当前支持 `prefill-first`、`token-budget`、
   `chunked-prefill`
   与 `ragged-batch`（统一 Token-Budget 范式：先保障全部在途 Decode，剩余预算贪心混批
   prefill chunk）。
3. `preemption_mode`（抢占驱逐模式）：当前固定为 `recompute`（尾部驱逐退回 WaitingQueue 队
   首重算）。
4. `watermark`（准入容量水印）：TODO 支持 Prefill 准入时预留空闲块安全垫。

与上述维度正交的 Paged 存储特性 prefix caching
（`PagedCacheConfig.is_prefix_caching_enabled`）：新请求的 Prefill
区间从 prefix cache 命中长度起算，K/V 落盘后再登记新写满的 cached block（见
`core/block_manager.py`）。
"""

import heapq
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from mini_infra.core.block_manager import BaseKVCacheManager
from mini_infra.core.request import (
    Request,
    RequestState,
    RequestStatus,
    validate_requests,
)
from mini_infra.core.types import (
    BatchingMethod,
    ChunkedPrefillConfig,
    PrefillFirstConfig,
    RaggedBatchConfig,
    SchedulerConfig,
    TokenBudgetConfig,
)


class ArrivalQueue:
    """按 arrival_ms 稳定排序的外部请求到达队列。

    Python 排序是稳定的：到达时间相同的请求保留调用方的提交顺序，作为 FCFS 次序。
    由于队列按到达时间有序，“已到达”的请求恒为队首前缀，出队为 O(1)，无需每轮全量扫描。
    """

    def __init__(self, states: Iterable[RequestState]):
        self._requests: deque[RequestState] = deque(
            sorted(states, key=lambda state: state.request.arrival_ms)
        )

    def __len__(self) -> int:
        return len(self._requests)

    def __bool__(self) -> bool:
        return bool(self._requests)

    def __iter__(self):
        return iter(self._requests)

    def pop_arrived(self, clock_ms: float) -> list[RequestState]:
        """取出所有 arrival_ms <= clock_ms 的已到达请求，转入 WaitingQueue。"""
        arrived: list[RequestState] = []
        while self._requests and self._requests[0].request.arrival_ms <= clock_ms:
            arrived.append(self._requests.popleft())
        return arrived

    def next_arrival_ms(self) -> float:
        """下一个请求的到达时间；队列为空时抛出 IndexError。"""
        return self._requests[0].request.arrival_ms


class WaitingQueue:
    """已到达但尚未分配 batch slot 的就绪等待队列。

    TODO(queue_policy): 当前仅实现 FCFS 次序（deque FIFO）；后续接入 `queue_policy`
    （"fcfs" | "priority" | "srtf"）
    时，在此处按策略比较器维护出队优先级，以及支持抢占回退请求的队首/按序重插（prepend_preempted）。
    """

    def __init__(self, states: Iterable[RequestState] | None = None):
        self._requests: deque[RequestState] = deque()
        if states:
            self.extend(states)

    def __len__(self) -> int:
        return len(self._requests)

    def __bool__(self) -> bool:
        return bool(self._requests)

    def __iter__(self):
        return iter(self._requests)

    @property
    def requests(self) -> tuple[RequestState, ...]:
        """当前等待队列的只读快照（FCFS 次序）。"""
        return tuple(self._requests)

    def append(self, state: RequestState) -> None:
        state.status = RequestStatus.WAITING
        self._requests.append(state)

    def prepend_preempted(self, state: RequestState) -> None:
        """将被抢占请求插回等待队列队首（最高恢复优先级，防止饥饿，状态保持
        PREEMPTED）。"""
        state.status = RequestStatus.PREEMPTED
        self._requests.appendleft(state)

    def extend(self, states: Iterable[RequestState]) -> None:
        for state in states:
            self.append(state)

    def pop_batch(self, limit: int) -> list[RequestState]:
        """按就绪次序取出至多 limit 个就绪请求用于调度入场。"""
        popped: list[RequestState] = []
        while self._requests and len(popped) < limit:
            popped.append(self._requests.popleft())
        return popped


class RunningQueue:
    """正在占用 batch slot 进行计算的活跃请求队列。

    当物理块耗尽触发 recompute 抢占时，按当前 `queue_policy` 逆序（FCFS 下选尾部最晚入场请
    求）驱逐 Victim，
    回收其 batch slot 与 physical block 并退回 WaitingQueue 队首。
    """

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity 必须大于 0")
        self.capacity = capacity
        self._requests: list[RequestState] = []
        self._free_batch_slots: list[int] = list(range(capacity))
        heapq.heapify(self._free_batch_slots)

    def __len__(self) -> int:
        return len(self._requests)

    def __bool__(self) -> bool:
        return bool(self._requests)

    def __iter__(self):
        return iter(self._requests)

    @property
    def free_batch_slots(self) -> tuple[int, ...]:
        """空闲 batch slot 号的只读快照（按最小堆次序，非排序结果）。专供测试断言使用
        （Test-only）。"""
        return tuple(self._free_batch_slots)

    @property
    def num_free_batch_slots(self) -> int:
        return len(self._free_batch_slots)

    @property
    def requests(self) -> tuple[RequestState, ...]:
        """当前活跃队列的只读快照。"""
        return tuple(self._requests)

    @property
    def prefilling_requests(self) -> tuple[RequestState, ...]:
        """Prompt 尚未全部写入 KV Cache 的 chunked prefill 请求（按入场 FCFS 次序）。"""
        return tuple(s for s in self._requests if s.is_prefilling)

    @property
    def decoding_requests(self) -> tuple[RequestState, ...]:
        """Prompt 已全部写入 KV Cache、逐步 Decode 的请求。"""
        return tuple(s for s in self._requests if not s.is_prefilling)

    def can_admit(self) -> bool:
        return bool(self._free_batch_slots)

    def admit(
        self, states: Sequence[RequestState], clock_ms: float
    ) -> list[RequestState]:
        """将就绪请求分配最小空闲 batch slot 并标记 RUNNING 状态，加入运行中队列。

        cache_length 不在此设置：由调度步按 ScheduledRequest 推进。
        """
        if len(states) > len(self._free_batch_slots):
            raise ValueError(
                f"可用 batch slot 不足：需要 {len(states)}，剩余 {len(self._free_batch_slots)}"
            )
        for state in states:
            state.status = RequestStatus.RUNNING
            if state.admitted_ms is None:
                state.admitted_ms = clock_ms
            state.batch_slot_idx = heapq.heappop(self._free_batch_slots)
            self._requests.append(state)
        return list(states)

    def evict_victim(self, victim: RequestState) -> int:
        """驱逐被抢占的活跃请求：回收 batch slot、移出运行队列并重置为等待态，返回回收的
        batch_slot_idx。"""
        assert victim.batch_slot_idx is not None
        slot_idx = victim.batch_slot_idx
        heapq.heappush(self._free_batch_slots, slot_idx)
        self._requests.remove(victim)
        victim.mark_preempted()
        return slot_idx

    def process_step_output(
        self,
        token_ids: Sequence[int],
        clock_ms: float,
        eos_token_id: int | None = None,
        stop_on_eos: bool = True,
        states: Sequence[RequestState] | None = None,
    ) -> list[RequestState]:
        """记录本步产出的 Token，返回达到结束条件的请求列表。

        默认推进全部活跃请求（self._requests）；也可通过 states 指定只推进部分请求（如刚入
        场的批次）。
        """
        targets = self._requests if states is None else states
        finished: list[RequestState] = []
        for state, token_id in zip(targets, token_ids):
            if state.append_token(token_id, clock_ms, eos_token_id, stop_on_eos):
                finished.append(state)
        return finished

    def retire(self, finished: Sequence[RequestState]) -> None:
        """释放已结束请求的 batch slot，标记 FINISHED 状态并从活跃队列中移出。"""
        for state in finished:
            state.status = RequestStatus.FINISHED
            assert state.batch_slot_idx is not None
            heapq.heappush(self._free_batch_slots, state.batch_slot_idx)
        self._requests = [s for s in self._requests if s.status is RequestStatus.RUNNING]


def prepare_schedule(
    requests: Sequence[Request], max_running_requests: int
) -> tuple[list[RequestState], ArrivalQueue, float]:
    """校验输入并建立运行态与到达队列，返回 (states, queue, 初始逻辑时钟)。"""
    if max_running_requests < 1:
        raise ValueError("max_running_requests 必须大于 0")
    validate_requests(requests)
    states = [RequestState(req) for req in requests]
    return (
        states,
        ArrivalQueue(states),
        min(state.request.arrival_ms for state in states),
    )


class SchedulePhase(str, Enum):
    """一次调度事件所处阶段（PREFILL 仅含 Prefill chunk；DECODE 仅含 Decode；MIXED 同步混
    批 P+D）。"""

    PREFILL = "prefill"
    DECODE = "decode"
    MIXED = "mixed"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class ScheduledRequest:
    """单步迭代调度中单个请求的纯执行切片（不含阶段标签，对齐 vLLM V1 统一执行契约）。

    [start, end) 为本步在 state.all_token_ids 中的逻辑位置区间（end = start +
    num_scheduled_tokens）：
    - 普通 Decode：num_scheduled_tokens == 1、start == state.num_tokens - 1；
    - 初次 Prefill / Chunked Prefill / 抢占重算：num_scheduled_tokens >= 1，
      当 end == state.num_tokens 时写满当前逻辑序列并产出下一个 Token
      （should_sample=True）。
    """

    state: RequestState
    start: int
    num_scheduled_tokens: int
    should_sample: bool = True

    @property
    def end(self) -> int:
        return self.start + self.num_scheduled_tokens


def _item_recomputed_tokens(item: ScheduledRequest) -> int:
    """单个切片 [start, end) 与历史已算区间 [0, max_computed_tokens) 的重叠 Token 数。"""
    return max(0, min(item.end, item.state.max_computed_tokens) - item.start)


@dataclass(frozen=True)
class SchedulerOutput:
    """单步迭代调度的决策产出：承载本步执行阶段、纯执行切片与增量状态 diff / 观测统计。

    scheduled_items：按执行次序排列的全部本步切片（前 num_decode_items 项为单 Token Decode
    项，
      其余项为 Prefill / Chunk / 重算项，与 InputBatch / FlashAttentionBackend 的
      num_decode_seqs
      快路径及 commit_step 次序严格一致）。
    num_scheduled_tokens：
    - prefill-first / token-budget / chunked-prefill 的 PREFILL 步：左 Padding 计费 Token
      数
      （len(items) × max(item.num_scheduled_tokens)，prefix cache 命中部分不计费）；
    - ragged-batch 步（PREFILL / MIXED / DECODE）：真实 Token 总数
      sum(item.num_scheduled_tokens)（零 Padding 计费）；
    - DECODE 步：Decode 请求数。
    num_decode_items：scheduled_items 前导在途 Decode 切片数（0 <= num_decode_items <=
    len(scheduled_items)）。
    admitted_request_ids：本步首次入场（由 WAITING 转 RUNNING，不含 PREEMPTED 恢复重算）的
    request_idx 列表。
    num_recomputed_tokens：本步因抢占恢复而重算的真实 Token 数（不含 prefix cache 命中跳过
    部分）。
    is_oversize_prefill：token-budget 下队头请求单独已超预算、被单独放行的 PREFILL
    （oversize prefill）。
    new_blocks_by_batch_slot：本步增量获取了物理块的 (batch_slot_idx, appended_block_ids)
    稀疏列表
      （新入场/重算入场含 computed + allocated 初始块；在途请求仅在跨越物理块边界时含新增
      块）。
    retired_batch_slots：自上一次 schedule() 以来已完成或被抢占退场的 batch_slot_idx 列表
      （Runner 须在应用新入场块前先行清理）。
    preempted_request_ids：本步因物理块耗尽而被驱逐（recompute）退回 WaitingQueue 队首的
    request_idx 列表。
    """

    phase: SchedulePhase
    scheduled_items: tuple[ScheduledRequest, ...]
    num_scheduled_tokens: int
    num_decode_items: int = 0
    admitted_request_ids: tuple[int, ...] = ()
    num_recomputed_tokens: int = 0
    is_oversize_prefill: bool = False
    new_blocks_by_batch_slot: tuple[tuple[int, tuple[int, ...]], ...] = ()
    retired_batch_slots: tuple[int, ...] = ()
    preempted_request_ids: tuple[int, ...] = ()

    @property
    def num_prefill_chunks(self) -> int:
        """本步非 Decode（Prefill / Chunked Prefill / 重算）切片数；纯 DECODE 为 0。"""
        return len(self.scheduled_items) - self.num_decode_items

    @property
    def num_prefill_tokens(self) -> int:
        """本步计入 Prefill / 重算成本的 Token 数（纯 DECODE 为 0；MIXED 扣除 Decode 的 1
        Token/请求）。"""
        if self.num_decode_items == len(self.scheduled_items):
            return 0
        return self.num_scheduled_tokens - self.num_decode_items


class IterationScheduler:
    """迭代级请求调度器：持有等待/运行队列与逻辑块管理器，驱动单步调度与状态闭环。

    入场决策全部收敛于此，依次取 WaitingQueue 就绪前缀的交集（均为前缀截断，可交换、可组
    合）：
    1. batching method 约束：continuous-batching 有 free batch slot 即可入场；
       fixed-batching / none 须等
       RunningQueue 完全排空（wave barrier）；
    2. batch slot 约束：至多 RunningQueue.num_free_batch_slots 个；
    3. KV 显存约束（仅 Paged）：KVCacheManager 空闲 physical block 可容纳的前缀（须整段
       Prompt 放得下，
       并预留 chunked prefill 在途请求尚未写入的 Prompt 块；prefix cache 命中的块无需新分
       配；
       TODO(watermark): 后续在此支持预留 watermark 比例的空闲块防抢占抖动）；
    4. batching policy 约束：
       - PrefillFirstConfig：不再截断；
       - TokenBudgetConfig：按 token budget 截断，且 RunningQueue 非空时禁止连续两步
         PREFILL
         （decode protection），以限制 Prefill burst 对在途请求 ITL 的冲击；
       - ChunkedPrefillConfig：不截断请求数而是切分 Prompt——在途 chunked prefill 请求与新
         入场
         请求共享 token budget（每请求 chunk 上限 token_budget // 候选数），同样启用
         decode protection（P/D 相位互斥）；
       - RaggedBatchConfig：采用统一 Token-Budget 范式——解除 P/D 相位互斥，每步先保障
         全部在途 Decode（1 Token/请求），剩余真实 Token 预算按 FCFS 贪心切分并混批在途与
         新入场
         prefill chunk（零 Padding 计费）。

    prefix caching（仅 Paged）：新请求的 Prefill 区间从 prefix cache 命中长度起算（命中部
    分不计入
    token budget），入场时引用命中的 cached block；每步 K/V 落盘后（commit_step）再把新写
    满的块登记为
    cached block，保证同批请求只会命中 K/V 已写入的块。

    chunked prefill 与 ragged-batch 均在 commit_step 内按完成切片推进
    RequestState.cache_length（已写 KV Cache
    的 Token 数）；序列写满的当步产出下一个 Token，之后逐步 Decode；物理块耗尽时按
    recompute 尾部驱逐抢占。
    """

    def __init__(
        self,
        scheduler_config: SchedulerConfig,
        batching_method: BatchingMethod,
        kv_cache_manager: BaseKVCacheManager,
    ) -> None:
        if scheduler_config.max_running_requests is None:
            raise ValueError("scheduler_config.max_running_requests 必须为已解析的正整数")
        self.scheduler_config = scheduler_config
        self.batching_method = batching_method
        self.waiting_queue = WaitingQueue()
        self.running_queue = RunningQueue(scheduler_config.max_running_requests)
        # 逻辑块管理器（Paged 注入 KVCacheManager，Dense 基线注入 NullKVCacheManager）
        self.kv_cache_manager = kv_cache_manager
        self._last_phase: SchedulePhase | None = None
        self._pending_retired_slots: list[int] = []

    @property
    def has_unfinished_requests(self) -> bool:
        """等待队列或运行队列中是否仍有未完成请求。"""
        return bool(self.waiting_queue or self.running_queue)

    def add_requests(self, states: Iterable[RequestState]) -> None:
        """将已到达请求推入等待队列。"""
        self.waiting_queue.extend(states)

    def flush_retired_slots(self) -> tuple[int, ...]:
        """取出并清空暂存的已退场 batch_slot_idx 列表（供引擎在队列排空时同步清理
        InputBatch）。"""
        if not self._pending_retired_slots:
            return ()
        retired = tuple(self._pending_retired_slots)
        self._pending_retired_slots.clear()
        return retired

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
            case RaggedBatchConfig(token_budget=token_budget):
                output = self._schedule_ragged(token_budget, clock_ms)
            case _:
                raise TypeError(f"未知 batching_policy: {type(policy).__name__}")
        if output is None:
            return None
        self._last_phase = output.phase
        return output

    def commit_step(
        self,
        scheduler_output: SchedulerOutput,
        token_ids: Sequence[int],
        clock_ms: float,
        eos_token_id: int | None = None,
        stop_on_eos: bool = True,
    ) -> list[RequestState]:
        """根据本步前向产出的 Token 推进请求状态，登记新写满的 cached block，回收已完成请
        求的逻辑块与 batch slot。

        token_ids 与 scheduled_items 中 should_sample=True 的项一一对应（前导 Decode 项在
        前，
        写满当前逻辑序列的 Prefill / 重算项在后；中间 chunk 不产出 Token）。
        """
        sampled_states: list[RequestState] = []
        for item in scheduler_output.scheduled_items:
            state = item.state
            state.num_recomputed_tokens += _item_recomputed_tokens(item)
            state.cache_length = item.end
            if item.end > state.max_computed_tokens:
                state.max_computed_tokens = item.end
            self.kv_cache_manager.cache_blocks(state)
            if item.should_sample:
                sampled_states.append(state)
        finished = self.running_queue.process_step_output(
            token_ids,
            clock_ms,
            eos_token_id,
            stop_on_eos,
            states=sampled_states,
        )
        if finished:
            for state in finished:
                assert state.batch_slot_idx is not None
                self._pending_retired_slots.append(state.batch_slot_idx)
                self.kv_cache_manager.free(state.request.request_idx)
            self.running_queue.retire(finished)
        return finished

    def _preempt_victim(self, victim: RequestState, preempted_ids: list[int]) -> None:
        """驱逐指定 Victim（recompute）：释放物理块与 batch slot，重置进度并插回
        WaitingQueue 队首。"""
        self.kv_cache_manager.free(victim.request.request_idx)
        retired_slot = self.running_queue.evict_victim(victim)
        self._pending_retired_slots.append(retired_slot)
        self.waiting_queue.prepend_preempted(victim)
        preempted_ids.append(victim.request.request_idx)

    def _pick_victim(self, protected: set[int]) -> RequestState:
        """从尾部挑选尚未在本步完成分配的 Victim：优先驱逐在途 Prefill/重算，其次驱逐在途
        Decode 尾部。"""
        for group in (
            self.running_queue.prefilling_requests,
            self.running_queue.decoding_requests,
        ):
            for candidate in reversed(group):
                if candidate.request.request_idx not in protected:
                    return candidate
        raise AssertionError("调用方须保证至少存在一个未受保护的在途请求")

    def _allocate_running_slots(
        self,
        state: RequestState,
        num_scheduled_tokens: int,
        *,
        protected: set[int],
        preempted_ids: list[int],
    ) -> tuple[int, ...] | None:
        """为在途请求分配 num_scheduled_tokens 所需物理块；块不足时循环驱逐尾部 Victim 直
        至分配成功或自身被驱逐。

        返回新增块号元组（未跨块为 ()）；若自身因优先级最低被驱逐则返回 None；
        若全队列仅剩自身仍无法分配，抛出 RuntimeError（单请求超出物理池上限）。
        """
        while True:
            allocated = self.kv_cache_manager.allocate_slots(
                state.request.request_idx, num_scheduled_tokens
            )
            if allocated is not None:
                return allocated
            if len(self.running_queue) == 1:
                raise RuntimeError(
                    "单请求所需 Paged KV Cache 物理块超出 num_blocks 上限，请增大 num_blocks"
                )
            victim = self._pick_victim(protected)
            self._preempt_victim(victim, preempted_ids)
            if victim is state:
                return None

    def _try_schedule_running_item(
        self,
        state: RequestState,
        num_scheduled_tokens: int,
        *,
        protected: set[int],
        preempted_ids: list[int],
        new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]],
    ) -> ScheduledRequest | None:
        """为单个在途请求分配本步物理块并产出执行切片；若已被前序抢占或本次自我抢占则返回
        None。"""
        if state.status is not RequestStatus.RUNNING:
            return None
        start = state.cache_length
        allocated = self._allocate_running_slots(
            state,
            num_scheduled_tokens,
            protected=protected,
            preempted_ids=preempted_ids,
        )
        if allocated is None:
            return None
        protected.add(state.request.request_idx)
        assert state.batch_slot_idx is not None
        if allocated:
            new_blocks_by_batch_slot.append((state.batch_slot_idx, allocated))
        return ScheduledRequest(
            state=state,
            start=start,
            num_scheduled_tokens=num_scheduled_tokens,
            should_sample=(start + num_scheduled_tokens == state.num_tokens),
        )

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
            computed = self.kv_cache_manager.allocate_computed_blocks(state)
            if state.num_preemptions == 0:
                state.prefix_cache_hit_tokens = computed.num_tokens
            state.cache_length = computed.num_tokens
            starts.append(computed.num_tokens)
            if computed.block_ids:
                assert state.batch_slot_idx is not None
                computed_by_batch_slot[state.batch_slot_idx] = computed.block_ids

        items: list[ScheduledRequest] = []
        for (state, num_scheduled_tokens), start in zip(admissions, starts):
            allocated = self.kv_cache_manager.allocate_slots(
                state.request.request_idx, num_scheduled_tokens
            )
            if allocated is None:
                raise RuntimeError(
                    "入场请求物理块分配失败（num_admissible 容量估算不一致），请增大 num_blocks"
                )
            assert state.batch_slot_idx is not None
            batch_slot_idx = state.batch_slot_idx
            delta_blocks = (*computed_by_batch_slot.pop(batch_slot_idx, ()), *allocated)
            if delta_blocks:
                new_blocks_by_batch_slot.append((batch_slot_idx, delta_blocks))
            items.append(
                ScheduledRequest(
                    state=state,
                    start=start,
                    num_scheduled_tokens=num_scheduled_tokens,
                    should_sample=(start + num_scheduled_tokens == state.num_tokens),
                )
            )
        return items, admitted_request_ids

    def _admission_candidates(
        self,
        *,
        prefilling_states: Sequence[RequestState] = (),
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
            prefilling_states=prefilling_states,
        )
        return candidates[:num_admissible]

    def _build_output(
        self,
        phase: SchedulePhase,
        items: Sequence[ScheduledRequest],
        num_scheduled_tokens: int,
        *,
        num_decode_items: int = 0,
        admitted_request_ids: Sequence[int] = (),
        is_oversize_prefill: bool = False,
        new_blocks_by_batch_slot: Sequence[tuple[int, tuple[int, ...]]] = (),
        preempted_ids: Sequence[int] = (),
    ) -> SchedulerOutput:
        num_recomputed_tokens = sum(_item_recomputed_tokens(item) for item in items)
        return SchedulerOutput(
            phase=phase,
            scheduled_items=tuple(items),
            num_scheduled_tokens=num_scheduled_tokens,
            num_decode_items=num_decode_items,
            admitted_request_ids=tuple(admitted_request_ids),
            num_recomputed_tokens=num_recomputed_tokens,
            is_oversize_prefill=is_oversize_prefill,
            new_blocks_by_batch_slot=tuple(new_blocks_by_batch_slot),
            retired_batch_slots=self.flush_retired_slots(),
            preempted_request_ids=tuple(preempted_ids),
        )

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
            item = self._try_schedule_running_item(
                state,
                1,
                protected=protected,
                preempted_ids=preempted,
                new_blocks_by_batch_slot=new_blocks_by_batch_slot,
            )
            if item is not None:
                items.append(item)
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
            (state, state.num_tokens - self.kv_cache_manager.num_computed_tokens(state))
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
                rem = state.num_tokens - self.kv_cache_manager.num_computed_tokens(state)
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
        new_candidates = self._admission_candidates(prefilling_states=prefilling)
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
                item = self._try_schedule_running_item(
                    state,
                    num_scheduled_tokens,
                    protected=protected,
                    preempted_ids=preempted_ids,
                    new_blocks_by_batch_slot=new_blocks_by_batch_slot,
                )
                if item is not None:
                    items.append(item)

            admitted_request_ids: tuple[int, ...] = ()
            if not preempted_ids and new_candidates:
                admissions = [
                    (
                        state,
                        min(
                            state.num_tokens
                            - self.kv_cache_manager.num_computed_tokens(state),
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

    def _schedule_ragged(
        self, token_budget: int, clock_ms: float
    ) -> SchedulerOutput | None:
        """统一 Token-Budget 调度（ragged-batch）：零 Padding 计费、无 P/D 相位互斥、支持
        recompute 抢占。

        单步按三段优先级分配（sum(num_scheduled_tokens) <= token_budget 恒成立，无
        oversize prefill）：
        1. Step A：全部在途 Decode（每请求 1 Token；块不足时优先驱逐在途 Prefill 尾部，其
           次驱逐 Decode 尾部）；
        2. Step B：剩余预算按 FCFS 贪心分配给在途未写满请求（chunked prefill / 抢占重
           算）；
        3. Step C：仅当 Step A/B 未发生任何抢占且仍有剩余预算时，按 FCFS 贪心接纳
           WaitingQueue 请求
           （被抢占恢复的请求位于队首优先恢复）。
        """
        decode_items: list[ScheduledRequest] = []
        prefill_items: list[ScheduledRequest] = []
        new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]] = []
        protected: set[int] = set()
        preempted_ids: list[int] = []

        # Step A：在途 Decode 优先分配（每请求 1 Token）
        for state in self.running_queue.decoding_requests:
            item = self._try_schedule_running_item(
                state,
                1,
                protected=protected,
                preempted_ids=preempted_ids,
                new_blocks_by_batch_slot=new_blocks_by_batch_slot,
            )
            if item is not None:
                decode_items.append(item)

        remaining_budget = token_budget - len(decode_items)

        # Step B：剩余预算推进在途 Prefill / 重算 chunk
        for state in self.running_queue.prefilling_requests:
            if remaining_budget <= 0:
                break
            num_scheduled_tokens = min(
                state.num_tokens - state.cache_length, remaining_budget
            )
            item = self._try_schedule_running_item(
                state,
                num_scheduled_tokens,
                protected=protected,
                preempted_ids=preempted_ids,
                new_blocks_by_batch_slot=new_blocks_by_batch_slot,
            )
            if item is not None:
                prefill_items.append(item)
                remaining_budget -= num_scheduled_tokens

        # Step C：本步无抢占且仍有剩余预算时，接纳 WaitingQueue 前缀（含队首待恢复请求）
        admitted_request_ids: tuple[int, ...] = ()
        if not preempted_ids and remaining_budget > 0:
            admissible = self._admission_candidates(
                prefilling_states=self.running_queue.prefilling_requests,
            )
            admissions: list[tuple[RequestState, int]] = []
            for state in admissible:
                if remaining_budget <= 0:
                    break
                start = self.kv_cache_manager.num_computed_tokens(state)
                num_scheduled_tokens = min(state.num_tokens - start, remaining_budget)
                admissions.append((state, num_scheduled_tokens))
                remaining_budget -= num_scheduled_tokens
            if admissions:
                new_items, admitted_request_ids = self._admit_and_allocate(
                    admissions,
                    clock_ms,
                    new_blocks_by_batch_slot,
                )
                prefill_items.extend(new_items)

        if not decode_items and not prefill_items:
            return None
        items = (*decode_items, *prefill_items)
        total_scheduled_tokens = sum(item.num_scheduled_tokens for item in items)
        if decode_items and prefill_items:
            phase = SchedulePhase.MIXED
        elif prefill_items:
            phase = SchedulePhase.PREFILL
        else:
            phase = SchedulePhase.DECODE
        return self._build_output(
            phase,
            items,
            total_scheduled_tokens,
            num_decode_items=len(decode_items),
            admitted_request_ids=admitted_request_ids,
            new_blocks_by_batch_slot=new_blocks_by_batch_slot,
            preempted_ids=preempted_ids,
        )
