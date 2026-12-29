"""三级调度队列（ArrivalQueue -> WaitingQueue -> RunningQueue）、入场退场管理与迭代级
Scheduler。

本模块只负责调度状态机的纯逻辑转移，不执行模型前向，也不管理物理显存：
- ArrivalQueue：外部到达流（arrival_ms > clock_ms 的未来请求，按到达时间排序）；
- WaitingQueue：已到达但未分配 batch slot 的就绪等待队列（RequestStatus.WAITING /
  PREEMPTED）；
- RunningQueue：已分配 batch slot 并在计算中的活跃队列（RequestStatus.RUNNING，batch slot
  池上限为 capacity），
  含 Prompt 尚未写满 KV Cache 的 chunked prefill 请求；
- BaseIterationScheduler：迭代调度器共享基座，承载队列转移、prefix caching 引用/登记、
  逻辑块分配与 recompute 抢占闭环；
- IterationScheduler：现代主干调度器，仅实现 `ragged-batch`（统一 Token-Budget 混批范
  式）；历史 P/D 相位互斥策略（`prefill-first` / `token-budget` / `chunked-prefill`）
  隔离于 `core/legacy/phase_exclusive_scheduler.py`
  （`PhaseExclusiveIterationScheduler`）。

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

import abc
import heapq
from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from mini_infra.config import (
    BatchingMethod,
    EngineConfig,
    PagedCacheConfig,
    RaggedBatchConfig,
)
from mini_infra.core.block_manager import (
    BaseKVCacheManager,
    BlockHash,
    ComputedBlocks,
    KVCacheManager,
    clamped_lookahead_tokens,
)
from mini_infra.core.kv_connector import (
    KVConnectorMetadata,
    KVConnectorOutput,
    KVConnectorScheduler,
    LRUOffloadingManager,
    OffloadingConnectorScheduler,
)
from mini_infra.core.request import (
    Request,
    RequestState,
    RequestStatus,
    validate_requests,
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

    def prepend(self, state: RequestState) -> None:
        """将 WAITING 请求插回等待队列队首（如异步外部 KV 加载完成，优先消费已预留 GPU
        块）。"""
        state.status = RequestStatus.WAITING
        self._requests.appendleft(state)

    def extend(self, states: Iterable[RequestState]) -> None:
        for state in states:
            self.append(state)

    def pop_head(self) -> RequestState:
        """取出等待队列队首单个请求。"""
        return self._requests.popleft()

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
        """仍处于 Prefill / 抢占重算阶段（`is_prefilling`）的在途请求（按入场 FCFS
        次序）。"""
        return tuple(s for s in self._requests if s.is_prefilling)

    @property
    def decoding_requests(self) -> tuple[RequestState, ...]:
        """已完成 Prefill / 重算、处于 Decode 或 Speculative Verify 阶段的在途请求。"""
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
    """一次调度事件所处阶段（PREFILL 仅含 Prefill / 重算 chunk；DECODE 仅含 Decode /
    Verify；MIXED 同步混批 P+D）。"""

    PREFILL = "prefill"
    DECODE = "decode"
    MIXED = "mixed"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class ScheduledRequest:
    """单步迭代调度中单个请求的纯执行切片（不含阶段标签，统一执行契约）。

    [start, end) 为本步在序列中的逻辑位置区间（end = start + num_scheduled_tokens）：
    - 普通 Decode：num_scheduled_tokens == 1、start == state.num_tokens - 1、
      scheduled_spec_token_ids 为空；
    - Speculative Verify：num_scheduled_tokens == 1 + len(scheduled_spec_token_ids)、
      start == state.num_tokens - 1，输入为
      [state.all_token_ids[start], *scheduled_spec_token_ids]，
      num_sampled_tokens == 1 + len(scheduled_spec_token_ids)；
    - 初次 Prefill / Chunked Prefill / 抢占重算：num_scheduled_tokens >= 1，
      当 end == state.num_tokens 时写满当前逻辑序列并产出下一个 Token
      （should_sample=True）。
    """

    state: RequestState
    start: int
    num_scheduled_tokens: int
    should_sample: bool = True
    scheduled_spec_token_ids: tuple[int, ...] = ()

    @property
    def end(self) -> int:
        return self.start + self.num_scheduled_tokens

    @property
    def num_sampled_tokens(self) -> int:
        """本切片需要经 lm_head 采样的尾部位置数（0 / 1 / 1 + k）。"""
        if not self.should_sample:
            return 0
        return 1 + len(self.scheduled_spec_token_ids)


def _item_recomputed_tokens(item: ScheduledRequest) -> int:
    """单个切片 [start, end) 与历史已算区间 [0, max_computed_tokens) 的重叠 Token 数。"""
    return max(0, min(item.end, item.state.max_computed_tokens) - item.start)


@dataclass(frozen=True)
class SchedulerOutput:
    """单步迭代调度的决策产出：承载本步执行阶段、纯执行切片与增量状态 diff / 观测统计。

    scheduled_items：按执行次序排列的全部本步切片（前 num_decode_items 项为在途 Decode /
      Speculative Verify 项——其中纯 1-Token Decode 置前以命中 InputBatch /
      FlashAttentionBackend 的 num_decode_seqs 快路径，多 Token Verify 置后；其余项为
      Prefill / Chunk / 重算项，与 commit_step 次序严格一致）。
    num_scheduled_tokens：
    - prefill-first / token-budget / chunked-prefill 的 PREFILL 步：左 Padding 计费 Token
      数（len(items) × max(item.num_scheduled_tokens)，prefix cache 命中部分不计费），
      其 DECODE 步为 Decode 请求数；
    - ragged-batch 步（PREFILL / MIXED / DECODE）：真实 Token 总数
      sum(item.num_scheduled_tokens)（零 Padding 计费，Verify 项计 1 + k）。
    num_decode_items：scheduled_items 前导在途 Decode / Speculative Verify 切片数
      （0 <= num_decode_items <= len(scheduled_items)）。
    admitted_request_ids：本步首次入场（由 WAITING 转 RUNNING，不含 PREEMPTED 恢复重算）的
      request_idx 列表。
    num_recomputed_tokens：本步因抢占恢复而重算的真实 Token 数（不含 prefix cache 命中跳过
      部分）。
    is_oversize_prefill：token-budget 下队头请求单独已超预算、被单独放行的 PREFILL
      （oversize prefill）。
    new_blocks_by_batch_slot：本步增量获取了 physical block 的
      (batch_slot_idx, appended_block_ids) 稀疏列表（新入场/重算入场含 computed +
      allocated 初始块；在途请求仅在跨越块边界时含新增块）。
    retired_batch_slots：自上一次 schedule() 以来已完成或被抢占退场的 batch_slot_idx 列表
      （Runner 须在应用截断与新入场块前先行清理）。
    truncated_blocks_by_batch_slot：上一步 Speculative Verify 跨块回滚后 block table 缩容
      的 (batch_slot_idx, new_num_blocks) 稀疏列表（Runner 须在应用新分配块前截断并清零
      残留尾部列）。
    preempted_request_ids：本步因 physical block 耗尽而被驱逐（recompute）退回
      WaitingQueue 队首的 request_idx 列表。
    kv_connector_metadata：本步随调度结果单次下发给数据面的 KV 异步加载/卸载作业计划
      （未启用或本步无传输作业时为 None）。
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
    truncated_blocks_by_batch_slot: tuple[tuple[int, int], ...] = ()
    preempted_request_ids: tuple[int, ...] = ()
    kv_connector_metadata: KVConnectorMetadata | None = None

    @property
    def num_prefill_chunks(self) -> int:
        """本步非 Decode（Prefill / Chunked Prefill / 重算）切片数；纯 DECODE 为 0。"""
        return len(self.scheduled_items) - self.num_decode_items

    @property
    def num_prefill_tokens(self) -> int:
        """本步计入 Prefill / 重算成本的 Token 数（纯 DECODE 为 0；MIXED 扣除 Decode /
        Verify 项的 Token 数）。"""
        if self.num_decode_items == len(self.scheduled_items):
            return 0
        decode_tokens = sum(
            item.num_scheduled_tokens
            for item in self.scheduled_items[: self.num_decode_items]
        )
        return self.num_scheduled_tokens - decode_tokens


class _RunningSkipReason(Enum):
    """在途请求未能在本步排入执行的原因（区分已被抢占与缺块暂缓）。"""

    PREEMPTED = "preempted"
    WAIT_FOR_BLOCKS = "wait_for_blocks"


class BaseIterationScheduler(abc.ABC):
    """迭代级请求调度器基座：持有等待/运行队列与逻辑块管理器，承载共享的入场、抢占与提交
    闭环。

    子类仅需实现具体的单步调度决策（`schedule`）与单步 Token 上限推导
    （`max_step_tokens`）；队列状态流转、prefix caching 引用与登记、物理块增量分配与
    recompute 抢占全部收敛于本基类。
    """

    def __init__(
        self,
        engine_config: EngineConfig,
        max_running_requests: int,
        num_blocks: int | None = None,
    ) -> None:
        if max_running_requests < 1:
            raise ValueError(
                f"max_running_requests 必须大于 0，实际为 {max_running_requests}"
            )
        self.engine_config = engine_config
        self.scheduler_config = engine_config.scheduler_config
        self.batching_method = engine_config.batching_method
        self.waiting_queue = WaitingQueue()
        self.running_queue = RunningQueue(max_running_requests)
        # 逻辑块管理器由调度器内部创建并独占持有（Paged 为 KVCacheManager，Dense 由
        # legacy 子类覆写为 NULL_KV_CACHE_MANAGER）
        self.kv_cache_manager: BaseKVCacheManager = self._create_kv_cache_manager(
            num_blocks
        )
        # 可选 KV Connector 控制面实例（主干由子类按 kv_offloading_config 构造，legacy
        # 基线恒为 None）
        self.kv_connector: KVConnectorScheduler | None = self._create_kv_connector()
        # TODO(kv-offloading): 接入 priority/srtf 队序时，将 WAITING_FOR_REMOTE_KVS
        # 并回 waiting_queue + skipped_waiting_requests 以严格保序
        self._waiting_for_remote_kvs: dict[int, RequestState] = {}
        self._num_speculative_tokens: int = 0
        self._pending_retired_batch_slots: list[int] = []
        self._pending_truncated_blocks: dict[int, int] = {}

    def _create_kv_cache_manager(self, num_blocks: int | None) -> BaseKVCacheManager:
        """按静态配置与运行期物理块数构造逻辑块管理器（主干默认构造 Paged
        KVCacheManager）。"""
        kv_cache_config = self.engine_config.kv_cache_config
        assert isinstance(kv_cache_config, PagedCacheConfig)
        if num_blocks is None:
            raise ValueError("Paged KV Cache 调度器必须提供 num_blocks")
        return KVCacheManager(
            kv_cache_config.block_size,
            num_blocks,
            is_prefix_caching_enabled=kv_cache_config.is_prefix_caching_enabled,
        )

    def _create_kv_connector(self) -> KVConnectorScheduler | None:
        """按静态配置构造可选 KV Connector 控制面实例（基类默认关闭，主干子类按需
        覆写）。"""
        return None

    def _num_lookahead_tokens(
        self, state: RequestState, num_scheduled_tokens: int
    ) -> int:
        """计算本步写入 num_scheduled_tokens 后为 Draft 预留的 lookahead Token 数。"""
        return clamped_lookahead_tokens(
            state,
            state.cache_length + num_scheduled_tokens,
            self._num_speculative_tokens,
        )

    def _commit_surviving_draft_and_rollback(
        self,
        state: RequestState,
        proposed_drafts: Sequence[int],
        *,
        did_reject_tokens: bool,
    ) -> None:
        """为未结束请求回填下一轮 spec_token_ids，并按需回滚多余物理块。"""
        max_next_drafts = max(
            0, state.request.max_new_tokens - state.num_output_tokens - 1
        )
        if self._num_speculative_tokens > 0:
            max_next_drafts = min(self._num_speculative_tokens, max_next_drafts)
        if proposed_drafts and max_next_drafts > 0:
            state.spec_token_ids = list(proposed_drafts[:max_next_drafts])
        # 即使 Target 未拒绝候选，若本轮实际保留的草稿少于预留上限（如 Draft 遇 EOS 提前
        # 停、临近 max_new_tokens 截断或跳过提议），仍需回收 schedule() 多预留的
        # lookahead 物理块。
        if did_reject_tokens or len(state.spec_token_ids) < self._num_speculative_tokens:
            new_num_blocks = self.kv_cache_manager.rollback_slots(
                state.request.request_idx,
                state.cache_length,
                num_lookahead_tokens=len(state.spec_token_ids),
            )
            if new_num_blocks is not None:
                assert state.batch_slot_idx is not None
                self._pending_truncated_blocks[state.batch_slot_idx] = new_num_blocks

    @property
    def waiting_for_remote_kvs(self) -> tuple[RequestState, ...]:
        """当前处于 WAITING_FOR_REMOTE_KVS 异步加载在途态请求的只读快照。"""
        return tuple(self._waiting_for_remote_kvs.values())

    @property
    def has_unfinished_requests(self) -> bool:
        """等待队列、远程 KV 加载在途态、运行队列或待收尾 KV 传输是否仍有未完成工作。"""
        has_pending_kv = (
            self.kv_connector is not None and self.kv_connector.has_pending_transfers
        )
        return bool(
            self.waiting_queue
            or self._waiting_for_remote_kvs
            or self.running_queue
            or has_pending_kv
        )

    def add_requests(self, states: Iterable[RequestState]) -> None:
        """将已到达请求推入等待队列。"""
        self.waiting_queue.extend(states)

    def flush_retired_batch_slots(self) -> tuple[int, ...]:
        """取出并清空暂存的已退场 batch_slot_idx 列表（供引擎在队列排空时同步清理
        InputBatch）。"""
        if not self._pending_retired_batch_slots:
            return ()
        retired = tuple(self._pending_retired_batch_slots)
        self._pending_retired_batch_slots.clear()
        return retired

    def flush_truncated_blocks(self) -> tuple[tuple[int, int], ...]:
        """取出并清空暂存的 block table 回滚截断指令 (batch_slot_idx, new_num_blocks)。"""
        if not self._pending_truncated_blocks:
            return ()
        truncated = tuple(self._pending_truncated_blocks.items())
        self._pending_truncated_blocks.clear()
        return truncated

    def reset_run_state(self) -> None:
        """空闲态下复位步级暂存状态与 KV 缓存统计，供常驻 EngineCore 开启新一轮隔离
        run()（保留跨轮热 prefix cache）。"""
        if self.has_unfinished_requests:
            raise RuntimeError("调度器仍存在未完成请求，不可复位")
        self._pending_retired_batch_slots.clear()
        self._pending_truncated_blocks.clear()
        if isinstance(self.kv_cache_manager, KVCacheManager):
            self.kv_cache_manager.reset_stats()
        if self.kv_connector is not None:
            self.kv_connector.reset_stats()

    def reset_prefix_cache(self) -> None:
        """清空调度器持有的 GPU L1 与可选 L2 外部 prefix cache 索引（仅 Paged 路径
        生效）。"""
        if isinstance(self.kv_cache_manager, KVCacheManager):
            self.kv_cache_manager.reset_prefix_cache()
        if self.kv_connector is not None:
            self.kv_connector.reset_prefix_cache()

    def apply_kv_transfer_completions(self, connector_output: KVConnectorOutput) -> None:
        """消化数据面回报的 KV 传输完成事件：解除源 GPU 块 pin、释放延迟释块，并将完成异
        步加载的请求登记 GPU cached block 后插回 WaitingQueue 队首。"""
        if self.kv_connector is None or not connector_output.has_finished_jobs:
            return
        assert isinstance(self.kv_cache_manager, KVCacheManager)
        completions = self.kv_connector.on_transfers_finished(connector_output)
        if completions.unpinned_gpu_block_ids:
            self.kv_cache_manager.unpin_blocks(completions.unpinned_gpu_block_ids)
        for request_idx in completions.released_delayed_request_ids:
            self.kv_cache_manager.free(request_idx)
        for request_idx in reversed(completions.completed_async_load_request_ids):
            state = self._waiting_for_remote_kvs.pop(request_idx)
            state.cache_length += state.pending_external_load_tokens
            state.pending_external_load_tokens = 0
            self.kv_cache_manager.cache_blocks(state)
            if state.num_preemptions > 0:
                self.waiting_queue.prepend_preempted(state)
            else:
                self.waiting_queue.prepend(state)

    @abc.abstractmethod
    def max_step_tokens(self, num_blocks: int, block_size: int) -> int:
        """返回本调度器在给定 physical block pool 容量下的单步最大展平 Token 数（供
        InputBatch 预分配）。"""

    @abc.abstractmethod
    def schedule(self, clock_ms: float) -> SchedulerOutput | None:
        """单遍执行调度决策、队列转移、batch slot 分配、逻辑块增量分配与 recompute 抢占；
        空闲时返回 None。"""

    def commit_step(
        self,
        scheduler_output: SchedulerOutput,
        sampled_token_ids: Sequence[Sequence[int]],
        clock_ms: float,
        eos_token_id: int | None = None,
        stop_on_eos: bool = True,
        *,
        draft_token_ids: Sequence[Sequence[int]] | None = None,
        kv_connector_output: KVConnectorOutput | None = None,
    ) -> list[RequestState]:
        """根据本步前向/验证产出的逐项采样 Token 序列与可选 KVConnectorOutput 推进请求状
        态、按需回填新一轮草稿、回滚被拒或未用满的 KV 块、登记新写满的 cached block，并回
        收已完成请求资源。

        sampled_token_ids（及可选 draft_token_ids）与 scheduled_items 中
        should_sample=True 项一一对应（中间 Prefill chunk 不产出 Token）：
        - 若本步携带 kv_connector_output，先处理异步 Load/Store 完成事件（含释放延迟释
          块与 WAITING_FOR_REMOTE_KVS 请求回归）；
        - 非验证项（Prefill 尾块 / 重算尾块 / 普通 1-Token Decode）：恰含 1 个 Token；
        - Speculative Verify 项（scheduled_spec_token_ids 非空）：含 1..(k+1) 个已接受 +
          Correction / Bonus Token；
        - 未结束且启用 Speculative Decoding 时，按
          `valid_cache_length + len(spec_token_ids)` 保留共享 block table（保住 Worker
          刚写入 Draft 的新候选槽位），多余尾部块即时释放并通过
          `_pending_truncated_blocks` 同步给双 `InputBatch`。
        """
        if kv_connector_output is not None:
            self.apply_kv_transfer_completions(kv_connector_output)
        if not scheduler_output.scheduled_items:
            return []

        finished: list[RequestState] = []
        sampled_iter = iter(sampled_token_ids)
        draft_iter = iter(draft_token_ids) if draft_token_ids is not None else None
        for item in scheduler_output.scheduled_items:
            state = item.state
            if not item.scheduled_spec_token_ids:
                # 非 Speculative Verify 项（Prefill / Chunked Prefill / 重算 / 普通
                # 1-Token Decode）：写入 [start, end) 均为已确认 Token，直接推进
                # cache_length 并登记满块。
                state.num_recomputed_tokens += _item_recomputed_tokens(item)
                state.cache_length = item.end
                state.max_computed_tokens = max(state.max_computed_tokens, item.end)
                self.kv_cache_manager.cache_blocks(state)
                if item.should_sample:
                    # 即使本步因 token_budget 截断退化为 1-Token Decode，旧候选也已
                    # 失效，须清空。
                    state.spec_token_ids.clear()
                    token_ids = next(sampled_iter)
                    proposed_drafts = next(draft_iter) if draft_iter is not None else ()
                    is_finished = state.append_token(
                        token_ids[0], clock_ms, eos_token_id, stop_on_eos
                    )
                    if is_finished:
                        finished.append(state)
                    else:
                        self._commit_surviving_draft_and_rollback(
                            state, proposed_drafts, did_reject_tokens=False
                        )
                continue

            # Speculative Verify 项：清空已消费候选，按实际提交长度回滚多余 KV 物理块。
            state.spec_token_ids.clear()
            token_ids = next(sampled_iter)
            proposed_drafts = next(draft_iter) if draft_iter is not None else ()
            num_emitted, is_finished = state.append_tokens(
                token_ids, clock_ms, eos_token_id, stop_on_eos
            )
            valid_cache_length = item.start + num_emitted
            state.cache_length = valid_cache_length
            state.max_computed_tokens = max(state.max_computed_tokens, valid_cache_length)
            if is_finished:
                self.kv_cache_manager.cache_blocks(state)
                finished.append(state)
                continue

            self._commit_surviving_draft_and_rollback(
                state,
                proposed_drafts,
                did_reject_tokens=valid_cache_length < item.end,
            )
            self.kv_cache_manager.cache_blocks(state)

        self.kv_cache_manager.record_block_utilization()

        if finished:
            for state in finished:
                assert state.batch_slot_idx is not None
                self._pending_truncated_blocks.pop(state.batch_slot_idx, None)
                self._pending_retired_batch_slots.append(state.batch_slot_idx)
                should_delay_free = (
                    self.kv_connector is not None
                    and self.kv_connector.on_request_finished(state.request.request_idx)
                )
                if not should_delay_free:
                    self.kv_cache_manager.free(state.request.request_idx)
            self.running_queue.retire(finished)
        return finished

    def _preempt_victim(self, victim: RequestState, preempted_ids: list[int]) -> None:
        """驱逐指定 Victim（recompute）：释放物理块与 batch slot，重置进度并插回
        WaitingQueue 队首。"""
        self.kv_cache_manager.free(victim.request.request_idx)
        retired_batch_slot_idx = self.running_queue.evict_victim(victim)
        self._pending_truncated_blocks.pop(retired_batch_slot_idx, None)
        self._pending_retired_batch_slots.append(retired_batch_slot_idx)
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

    def _reclaim_one_waiting_remote_blocks(self) -> bool:
        """极端小池仅剩单条活跃请求仍缺块时，回收等待队列尾部已完成远程加载、尚未入场请
        求的预分配 GPU 块（其块已登记至 GPU L1 且留存 CPU L2）。"""
        for state in reversed(self.waiting_queue.requests):
            if state.cache_length > 0:
                self.kv_cache_manager.free(state.request.request_idx)
                state.cache_length = 0
                return True
        return False

    def _allocate_running_slots(
        self,
        state: RequestState,
        num_scheduled_tokens: int,
        *,
        protected: set[int],
        preempted_ids: list[int],
        num_lookahead_tokens: int = 0,
    ) -> tuple[int, ...] | _RunningSkipReason:
        """为在途请求分配 num_scheduled_tokens（及可选 num_lookahead_tokens）所需物理
        块；块不足时先检查延迟释块守门，再循环驱逐尾部 Victim 直至分配成功或自身被驱逐。

        返回新增块号元组（未跨块为 ()）；若因延迟释块或在途远程加载暂缓返回
        `WAIT_FOR_BLOCKS`，若自身被驱逐返回 `PREEMPTED`；若全队列仅剩自身且无可回收远
        程块或待释块时，抛出 RuntimeError（单请求超出 physical block pool 上限）。
        """
        while True:
            allocated_block_ids = self.kv_cache_manager.allocate_slots(
                state.request.request_idx,
                num_scheduled_tokens,
                num_lookahead_tokens=num_lookahead_tokens,
            )
            if allocated_block_ids is not None:
                return allocated_block_ids
            if (
                self.kv_connector is not None
                and self.kv_connector.has_pending_block_frees
            ):
                return _RunningSkipReason.WAIT_FOR_BLOCKS
            if len(self.running_queue) == 1:
                if self._reclaim_one_waiting_remote_blocks():
                    continue
                if self._waiting_for_remote_kvs:
                    return _RunningSkipReason.WAIT_FOR_BLOCKS
                raise RuntimeError(
                    "单请求所需 Paged KV Cache 物理块超出 num_blocks 上限，请增大 num_blocks"
                )
            victim = self._pick_victim(protected)
            self._preempt_victim(victim, preempted_ids)
            if victim is state:
                return _RunningSkipReason.PREEMPTED

    def _try_schedule_running(
        self,
        state: RequestState,
        num_scheduled_tokens: int,
        *,
        protected: set[int],
        preempted_ids: list[int],
        new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]],
        scheduled_spec_token_ids: tuple[int, ...] = (),
    ) -> ScheduledRequest | _RunningSkipReason:
        """为单个在途请求分配本步物理块并产出执行切片；若被抢占或因缺块暂缓，返回对应
        `_RunningSkipReason`。"""
        if state.status is not RequestStatus.RUNNING:
            return _RunningSkipReason.PREEMPTED
        start = state.cache_length
        should_sample = (
            bool(scheduled_spec_token_ids)
            or start + num_scheduled_tokens == state.num_tokens
        )
        num_lookahead_tokens = (
            self._num_lookahead_tokens(state, num_scheduled_tokens)
            if should_sample
            else 0
        )
        allocated_block_ids = self._allocate_running_slots(
            state,
            num_scheduled_tokens,
            protected=protected,
            preempted_ids=preempted_ids,
            num_lookahead_tokens=num_lookahead_tokens,
        )
        if isinstance(allocated_block_ids, _RunningSkipReason):
            return allocated_block_ids
        protected.add(state.request.request_idx)
        assert state.batch_slot_idx is not None
        if allocated_block_ids:
            new_blocks_by_batch_slot.append((state.batch_slot_idx, allocated_block_ids))
        return ScheduledRequest(
            state=state,
            start=start,
            num_scheduled_tokens=num_scheduled_tokens,
            should_sample=should_sample,
            scheduled_spec_token_ids=scheduled_spec_token_ids,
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
            computed = self.kv_cache_manager.get_computed_blocks(state)
            self.kv_cache_manager.allocate_slots(
                state.request.request_idx,
                0,
                local_computed_blocks=computed,
            )
            if state.num_preemptions == 0:
                state.prefix_cache_hit_tokens = computed.num_tokens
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
        kv_connector_metadata: KVConnectorMetadata | None = None,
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
            retired_batch_slots=self.flush_retired_batch_slots(),
            truncated_blocks_by_batch_slot=self.flush_truncated_blocks(),
            preempted_request_ids=tuple(preempted_ids),
            kv_connector_metadata=kv_connector_metadata,
        )


class IterationScheduler(BaseIterationScheduler):
    """现代主干迭代级请求调度器：实现 ragged-batch（统一 Token-Budget 混批调度）与可选 KV
    Connector 异步卸载/加载编排。"""

    def __init__(
        self,
        engine_config: EngineConfig,
        max_running_requests: int,
        num_blocks: int,
    ) -> None:
        policy = engine_config.scheduler_config.batching_policy
        if not isinstance(policy, RaggedBatchConfig):
            raise TypeError(
                "IterationScheduler 仅支持 RaggedBatchConfig，"
                f"实际为 {type(policy).__name__}"
            )
        super().__init__(engine_config, max_running_requests, num_blocks)
        assert isinstance(self.kv_cache_manager, KVCacheManager)
        self.kv_cache_manager: KVCacheManager = self.kv_cache_manager
        self._token_budget = policy.token_budget
        self._num_speculative_tokens = (
            engine_config.speculative_config.num_speculative_tokens
            if engine_config.speculative_config is not None
            else 0
        )

    def _create_kv_connector(self) -> KVConnectorScheduler | None:
        """按 kv_offloading_config 构造 OffloadingConnectorScheduler（未启用返回
        None）。"""
        offloading_cfg = self.engine_config.kv_offloading_config
        if offloading_cfg is None:
            return None
        kv_cache_cfg = self.engine_config.kv_cache_config
        assert isinstance(kv_cache_cfg, PagedCacheConfig)
        offloading_manager = LRUOffloadingManager(offloading_cfg.num_cpu_blocks)
        return OffloadingConnectorScheduler(
            offloading_manager,
            block_size=kv_cache_cfg.block_size,
            sync_load_max_blocks=offloading_cfg.sync_load_max_blocks,
        )

    def max_step_tokens(self, num_blocks: int, block_size: int) -> int:
        return self._token_budget

    def schedule(self, clock_ms: float) -> SchedulerOutput | None:
        """单遍执行调度决策、队列转移、batch slot 分配、逻辑块增量分配、recompute 抢占与
        KV Connector 作业打包；完全空闲时返回 None。"""
        return self._schedule_ragged(self._token_budget, clock_ms)

    def _record_first_admission_hits(
        self, state: RequestState, gpu_hit_tokens: int, ext_hit_tokens: int
    ) -> None:
        """首次入场（非抢占重算）时记录 L1/L2 prefix cache 命中统计。"""
        if state.num_preemptions != 0:
            return
        state.prefix_cache_hit_tokens = gpu_hit_tokens
        self.kv_cache_manager.record_prefix_cache_lookup(
            state.request.request_idx, state.request.prompt_len, gpu_hit_tokens
        )
        if self.kv_connector is not None:
            state.external_cache_hit_tokens = ext_hit_tokens
            self.kv_connector.record_prompt_lookup(
                state.request.request_idx, state.request.prompt_len, ext_hit_tokens
            )

    def _admit_waiting(
        self,
        remaining_budget: int,
        clock_ms: float,
        new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]],
    ) -> tuple[list[ScheduledRequest], tuple[int, ...]]:
        """Step C 统一准入：按 FCFS 接纳 WaitingQueue 请求（含纯 GPU、sync_load 快路径、
        async_load 重叠路径与已完成异步加载恢复入场）。"""
        block_size = self.kv_cache_manager.block_size
        items: list[ScheduledRequest] = []
        admitted_request_ids: list[int] = []

        while (
            self.waiting_queue and remaining_budget > 0 and self.running_queue.can_admit()
        ):
            state = self.waiting_queue.requests[0]
            reserved_states = (
                *self.running_queue.prefilling_requests,
                *self._waiting_for_remote_kvs.values(),
            )
            if (
                self.kv_cache_manager.num_admissible(
                    (state,),
                    reserved_states=reserved_states,
                    num_lookahead_tokens=self._num_speculative_tokens,
                )
                == 0
            ):
                break

            is_resuming_remote_load = state.cache_length > 0
            computed: ComputedBlocks | None = None
            gpu_hit_tokens = 0
            ext_tokens = 0
            should_load_async = False
            ext_block_hashes: tuple[BlockHash, ...] = ()
            if not is_resuming_remote_load:
                computed = self.kv_cache_manager.get_computed_blocks(state)
                gpu_hit_tokens = computed.num_tokens
                if self.kv_connector is not None:
                    max_full_blocks = (state.num_tokens - 1) // block_size
                    all_block_hashes = self.kv_cache_manager.block_hashes(
                        state, max_full_blocks
                    )
                    ext_tokens, should_load_async = (
                        self.kv_connector.get_num_new_matched_tokens(
                            state,
                            gpu_hit_tokens,
                            all_block_hashes,
                            has_running_requests=bool(self.running_queue),
                        )
                    )
                    if ext_tokens > 0:
                        gpu_hit_blocks = gpu_hit_tokens // block_size
                        ext_hit_blocks = ext_tokens // block_size
                        ext_block_hashes = all_block_hashes[
                            gpu_hit_blocks : gpu_hit_blocks + ext_hit_blocks
                        ]

            # async_load 重叠路径：预留 L1 命中与 L2 目标 GPU 块并延迟登记，进入
            # WAITING_FOR_REMOTE_KVS
            if ext_tokens > 0 and should_load_async:
                assert self.kv_connector is not None
                if (
                    len(self.running_queue) + len(self._waiting_for_remote_kvs)
                    >= self.running_queue.capacity
                ):
                    break
                allocated_block_ids = self.kv_cache_manager.allocate_slots(
                    state.request.request_idx,
                    0,
                    local_computed_blocks=computed,
                    num_external_computed_tokens=ext_tokens,
                    should_delay_cache_blocks=True,
                )
                if allocated_block_ids is None:
                    raise RuntimeError(
                        "异步外部加载目标块分配失败（容量估算不一致），请增大 num_blocks"
                    )
                self.waiting_queue.pop_head()
                self._record_first_admission_hits(state, gpu_hit_tokens, ext_tokens)
                self.kv_connector.update_state_after_alloc(
                    state,
                    dst_gpu_block_ids=allocated_block_ids,
                    load_block_hashes=ext_block_hashes,
                    is_async=True,
                )
                state.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                state.cache_length = gpu_hit_tokens
                state.pending_external_load_tokens = ext_tokens
                self._waiting_for_remote_kvs[state.request.request_idx] = state
                continue

            # 常规 / sync_load / 已完成异步加载恢复：当步直接入场进入 RunningQueue
            assert state.cache_length == 0 or (gpu_hit_tokens == 0 and ext_tokens == 0)
            start = (
                state.cache_length
                if is_resuming_remote_load
                else gpu_hit_tokens + ext_tokens
            )
            num_scheduled_tokens = min(state.num_tokens - start, remaining_budget)
            should_sample = start + num_scheduled_tokens == state.num_tokens
            num_lookahead_tokens = (
                clamped_lookahead_tokens(
                    state,
                    start + num_scheduled_tokens,
                    self._num_speculative_tokens,
                )
                if should_sample
                else 0
            )
            allocated_block_ids = self.kv_cache_manager.allocate_slots(
                state.request.request_idx,
                num_scheduled_tokens,
                local_computed_blocks=computed,
                num_external_computed_tokens=ext_tokens,
                num_lookahead_tokens=num_lookahead_tokens,
                should_delay_cache_blocks=False,
            )
            if allocated_block_ids is None:
                raise RuntimeError(
                    "入场请求物理块分配失败（num_admissible 容量估算不一致），请增大 num_blocks"
                )
            self.waiting_queue.pop_head()
            if state.admitted_ms is None:
                admitted_request_ids.append(state.request.request_idx)
            self.running_queue.admit([state], clock_ms)
            if not is_resuming_remote_load:
                self._record_first_admission_hits(state, gpu_hit_tokens, ext_tokens)
                state.cache_length = start
            if ext_tokens > 0:
                assert self.kv_connector is not None
                ext_hit_blocks = ext_tokens // block_size
                self.kv_connector.update_state_after_alloc(
                    state,
                    dst_gpu_block_ids=allocated_block_ids[:ext_hit_blocks],
                    load_block_hashes=ext_block_hashes,
                    is_async=False,
                )
            assert state.batch_slot_idx is not None
            delta_blocks = tuple(
                self.kv_cache_manager.block_table(state.request.request_idx)
            )
            if delta_blocks:
                new_blocks_by_batch_slot.append((state.batch_slot_idx, delta_blocks))
            items.append(
                ScheduledRequest(
                    state=state,
                    start=start,
                    num_scheduled_tokens=num_scheduled_tokens,
                    should_sample=should_sample,
                )
            )
            remaining_budget -= num_scheduled_tokens

        return items, tuple(admitted_request_ids)

    def _schedule_ragged(
        self, token_budget: int, clock_ms: float
    ) -> SchedulerOutput | None:
        """统一 Token-Budget 调度（ragged-batch）：零 Padding 计费、无 P/D 相位互斥、支持
        recompute 抢占与可选 KV Connector 异步加载/卸载。

        单步按三段优先级分配（sum(num_scheduled_tokens) <= token_budget 恒成立，无
        oversize prefill）：
        1. Step A：全部在途 Decode / Speculative Verify（普通 Decode 1 Token，Verify 为
           1 + k Token，受剩余预算预留与 remaining_output_tokens - 1 约束；块不足时先
           查延迟释块守门，否则优先驱逐在途 Prefill 尾部，其次驱逐 Decode 尾部）；
        2. Step B：剩余预算按 FCFS 贪心分配给在途未写满请求（chunked prefill / 抢占重
           算）；
        3. Step C：仅当 Step A/B 未发生抢占或延迟释块暂停且仍有剩余预算时，按 FCFS 贪心
           接纳 WaitingQueue 请求（被抢占恢复与异步加载完成的请求位于队首优先处理）。
        """
        prefill_items: list[ScheduledRequest] = []
        new_blocks_by_batch_slot: list[tuple[int, tuple[int, ...]]] = []
        protected: set[int] = set()
        preempted_ids: list[int] = []
        has_block_allocation_stall = False

        # Step A：在途 Decode / Speculative Verify 优先分配
        # 纯 1-Token Decode 置前（最大化 num_decode_seqs 命中 Split-KV Decode 快路径），
        # 多 Token Verify 置后，并为后续仍在 RUNNING 的在途 Decode 各预留 1 Token。
        decoding_states = self.running_queue.decoding_requests
        single_decode_items: list[ScheduledRequest] = []
        verify_items: list[ScheduledRequest] = []
        remaining_budget = token_budget
        num_active_decodes = len(decoding_states)
        for decode_idx, state in enumerate(decoding_states):
            # 抢占恒从 decoding_states 尾部逆序发生，存活请求始终为连续前缀
            # [0, num_active_decodes)，单调收缩尾界即可 O(1) 均摊计算预留预算。
            while (
                num_active_decodes > decode_idx
                and decoding_states[num_active_decodes - 1].status
                is not RequestStatus.RUNNING
            ):
                num_active_decodes -= 1
            if decode_idx >= num_active_decodes:
                break
            reserved_for_rest = num_active_decodes - 1 - decode_idx
            available_budget = remaining_budget - reserved_for_rest
            remaining_output_tokens = (
                state.request.max_new_tokens - state.num_output_tokens
            )
            num_spec_tokens = min(
                len(state.spec_token_ids),
                available_budget - 1,
                remaining_output_tokens - 1,
            )
            scheduled_spec_token_ids = tuple(state.spec_token_ids[:num_spec_tokens])
            num_scheduled_tokens = 1 + num_spec_tokens
            result = self._try_schedule_running(
                state,
                num_scheduled_tokens,
                protected=protected,
                preempted_ids=preempted_ids,
                new_blocks_by_batch_slot=new_blocks_by_batch_slot,
                scheduled_spec_token_ids=scheduled_spec_token_ids,
            )
            if isinstance(result, ScheduledRequest):
                if scheduled_spec_token_ids:
                    verify_items.append(result)
                else:
                    single_decode_items.append(result)
                remaining_budget -= num_scheduled_tokens
            elif result is _RunningSkipReason.WAIT_FOR_BLOCKS:
                has_block_allocation_stall = True
        decode_items = [*single_decode_items, *verify_items]

        # Step B：剩余预算推进在途 Prefill / 重算 chunk
        if not has_block_allocation_stall:
            for state in self.running_queue.prefilling_requests:
                if remaining_budget <= 0:
                    break
                num_scheduled_tokens = min(
                    state.num_tokens - state.cache_length, remaining_budget
                )
                result = self._try_schedule_running(
                    state,
                    num_scheduled_tokens,
                    protected=protected,
                    preempted_ids=preempted_ids,
                    new_blocks_by_batch_slot=new_blocks_by_batch_slot,
                )
                if isinstance(result, ScheduledRequest):
                    prefill_items.append(result)
                    remaining_budget -= num_scheduled_tokens
                elif result is _RunningSkipReason.WAIT_FOR_BLOCKS:
                    has_block_allocation_stall = True
                    break

        # Step C：本步无抢占或延迟释块暂停且仍有剩余预算时，接纳 WaitingQueue 前缀
        admitted_request_ids: tuple[int, ...] = ()
        if not preempted_ids and not has_block_allocation_stall and remaining_budget > 0:
            new_items, admitted_request_ids = self._admit_waiting(
                remaining_budget,
                clock_ms,
                new_blocks_by_batch_slot,
            )
            prefill_items.extend(new_items)

        items = (*decode_items, *prefill_items)
        kv_connector_metadata: KVConnectorMetadata | None = None
        if self.kv_connector is not None:
            kv_connector_metadata = self.kv_connector.build_connector_meta(
                items,
                self.kv_cache_manager.block_table,
                self.kv_cache_manager.block_hashes,
                self.kv_cache_manager.pin_blocks,
            )

        if not items:
            assert not admitted_request_ids and not new_blocks_by_batch_slot
            has_connector_work = kv_connector_metadata is not None or (
                self.kv_connector is not None and self.kv_connector.has_pending_transfers
            )
            if not has_connector_work:
                return None
            return self._build_output(
                SchedulePhase.DECODE,
                (),
                0,
                preempted_ids=preempted_ids,
                kv_connector_metadata=kv_connector_metadata,
            )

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
            kv_connector_metadata=kv_connector_metadata,
        )
