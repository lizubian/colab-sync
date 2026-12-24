

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import math

from colab_sync.kvcache import BlockManager
from colab_sync.sampler import SamplingParams


class SeqStatus(Enum):
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"

@dataclass
class Request:
    seq_id: int
    prompt: str
    prompt_ids: list[int]
    max_new_tokens: int
    eos_token_id: int | set[int] | list[int] | tuple[int, ...] | None = None
    sampling_params: SamplingParams | None = None
    output_ids: list[int] = field(default_factory=list)
    status: SeqStatus = SeqStatus.WAITING
    num_computed_tokens: int = 0

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def num_uncomputed_tokens(self) -> int:
        return self.total_len - self.num_computed_tokens

    @property
    def is_finished(self) -> bool:
        if len(self.output_ids) >= self.max_new_tokens:
            return True
        if self.eos_token_id is not None and self.output_ids:
            last_tok = self.output_ids[-1]
            if isinstance(self.eos_token_id, int):
                if last_tok == self.eos_token_id:
                    return True
            elif last_tok in self.eos_token_id:
                return True
        return False

@dataclass
class ScheduledItem:
    req: Request
    num_tokens: int                    # 本拍给该请求分配的 token 预算数
    slots: list[tuple[int, int]]       # 本拍新分配的物理槽位

@dataclass
class ChunkedSchedulerOutputs:
    scheduled_items: list[ScheduledItem] = field(default_factory=list)
    preempted_reqs: list[Request] = field(default_factory=list)

    @property
    def total_batched_tokens(self) -> int:
        return sum(item.num_tokens for item in self.scheduled_items)

class ChunkedScheduler:
    def __init__(
        self,
        block_manager: BlockManager,
        max_num_seqs: int,
        max_num_batched_tokens: int,
    ):
        if max_num_seqs <= 0 or max_num_batched_tokens <= 0:
            raise ValueError(
                f"max_num_seqs ({max_num_seqs}) 和 max_num_batched_tokens ({max_num_batched_tokens}) 必须为正整数"
            )
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

    def add_request(self, req: Request) -> None:
        if req.is_finished:
            req.status = SeqStatus.FINISHED
            return
        req.status = SeqStatus.WAITING
        self.waiting.append(req)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt_last_running(self) -> Request:
        victim = self.running.pop()
        self.block_manager.free_sequence(victim.seq_id)
        victim.num_computed_tokens = 0
        victim.status = SeqStatus.WAITING
        self.waiting.appendleft(victim)
        return victim

    def schedule(self) -> ChunkedSchedulerOutputs:
        """
        在 token_budget = self.max_num_batched_tokens 约束下，混排 running 与 waiting 请求。
        """
        outputs = ChunkedSchedulerOutputs()
        token_budget = self.max_num_batched_tokens

        # ======================================================================
        # TODO 1: 实现基于 Token Budget 的混合调度（Running 优先 + Chunked Prefill 准入）
        #
        # 阶段一：优先调度 self.running 中的请求（正序 i = 0 推进，覆盖 Decode 和未算完的 Chunked Prefill）
        #   while i < len(self.running) and token_budget > 0:
        #     1. req = self.running[i]
        #     2. 计算本拍要给它算几个 token：
        #          num_new = min(req.num_uncomputed_tokens, token_budget)
        #     3. 检查显存与 OOM 抢占（和阶段 1.8 一样，只是把 1 换成 num_new）：
        #          while not self.block_manager.can_allocate(req.seq_id, num_new):
        #            - 若 len(self.running) > 1：踢掉队尾 victim = self._preempt_last_running()，
        #              记录到 outputs.preempted_reqs；若 victim is req 则 break
        #            - 否则抛出 RuntimeError(...)
        #     4. 若 req 仍在 self.running[i]：
        #          slots = self.block_manager.allocate_slots(req.seq_id, num_new)
        #          outputs.scheduled_items.append(ScheduledItem(req, num_new, slots))
        #          token_budget -= num_new
        #          i += 1
        #
        # 阶段二：若本轮未发生抢占（not outputs.preempted_reqs），用剩余 token_budget 拉取 self.waiting：
        #   while self.waiting and len(self.running) < self.max_num_seqs and token_budget > 0:
        #     1. req = self.waiting[0]
        #     2. num_new = min(req.num_uncomputed_tokens, token_budget)  <-- Chunked Prefill 精髓！
        #     3. 若 not self.block_manager.can_allocate(req.seq_id, num_new): break
        #     4. self.waiting.popleft()
        #        slots = self.block_manager.allocate_slots(req.seq_id, num_new)
        #        req.status = SeqStatus.RUNNING
        #        self.running.append(req)
        #        outputs.scheduled_items.append(ScheduledItem(req, num_new, slots))
        #        token_budget -= num_new
        # ======================================================================

        # 阶段一：优先调度 self.running 中的请求（正序 i = 0 推进，覆盖 Decode 和未算完的 Chunked Prefill）
        i = 0
        while i < len(self.running) and token_budget > 0:
            req = self.running[i]
            num_tokens = min(req.num_uncomputed_tokens, token_budget)

            while not self.block_manager.can_allocate(req.seq_id, num_tokens):
                if len(self.running) > 1:
                    victim = self._preempt_last_running()
                    outputs.preempted_reqs.append(victim)
                    if victim is req:
                        break
                else:
                    raise RuntimeError(f"单条请求 {req.seq_id} 超出总 KV Cache 容量")        

            if i < len(self.running) and self.running[i] is req:
                slots = self.block_manager.allocate_slots(req.seq_id, num_tokens)
                outputs.scheduled_items.append(ScheduledItem(req, num_tokens, slots))
                token_budget -= num_tokens
                i += 1   

        # 阶段二：若本轮未发生抢占（not outputs.preempted_reqs），用剩余 token_budget 拉取 self.waiting：
        if not outputs.preempted_reqs:
            while (
                self.waiting
                and len(self.running) < self.max_num_seqs
                and token_budget > 0
            ):
                req = self.waiting[0]
                num_tokens = min(req.num_uncomputed_tokens, token_budget)

                if not self.block_manager.can_allocate(req.seq_id, num_tokens):
                    needed_blocks = math.ceil(
                        num_tokens / self.block_manager.block_size
                    )
                    if (
                        needed_blocks > self.block_manager.num_blocks
                        or not self.running
                    ):
                        raise RuntimeError(
                            f"单条请求 {req.seq_id} (本块长度 {num_tokens}) 超出总 KV Cache 容量"
                        )
                    break

                self.waiting.popleft()
                slots = self.block_manager.allocate_slots(req.seq_id, num_tokens)
                req.status = SeqStatus.RUNNING
                self.running.append(req)
                outputs.scheduled_items.append(ScheduledItem(req, num_tokens, slots))
                token_budget -= num_tokens

        return outputs

    def finish_completed(self, reqs: list[Request]) -> list[Request]:
        finished: list[Request] = []
        for req in reqs:
            if req.is_finished:
                req.status = SeqStatus.FINISHED
                self.block_manager.free_sequence(req.seq_id)
                self.running.remove(req)
                finished.append(req)
        return finished


@dataclass
class SchedulerOutputs:
    prefill_reqs: list[Request] = field(default_factory=list)
    decode_reqs: list[Request] = field(default_factory=list)
    preempted_reqs: list[Request] = field(default_factory=list)
    # 新增：记录本拍给每条 seq_id 新分配的物理槽位 [(phys_block_id, offset), ...]
    allocated_slots: dict[int, list[tuple[int, int]]] = field(default_factory=dict)


class ContinuousBatchingScheduler:
    """阶段 1.8 调度器（正序 FCFS + 记录每条请求本拍拿到的物理槽位）"""

    def __init__(self, block_manager: BlockManager, max_num_seqs: int):
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

    def add_request(self, req: Request) -> None:
        if req.is_finished:
            req.status = SeqStatus.FINISHED
            return
        req.status = SeqStatus.WAITING
        self.waiting.append(req)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt_last_running(self) -> Request:
        victim = self.running.pop()
        self.block_manager.free_sequence(victim.seq_id)
        victim.num_computed_tokens = 0
        victim.status = SeqStatus.WAITING
        self.waiting.appendleft(victim)
        return victim

    def schedule(self) -> SchedulerOutputs:
        outputs = SchedulerOutputs()
        i = 0
        while i < len(self.running):
            req = self.running[i]
            while not self.block_manager.can_allocate(req.seq_id, 1):
                if len(self.running) > 1:
                    victim = self._preempt_last_running()
                    outputs.preempted_reqs.append(victim)
                    if victim is req:
                        break
                else:
                    raise RuntimeError(f"单条请求 {req.seq_id} 超出总 KV Cache 容量")
            if i < len(self.running) and self.running[i] is req:
                slots = self.block_manager.allocate_slots(req.seq_id, 1)
                outputs.allocated_slots[req.seq_id] = slots
                outputs.decode_reqs.append(req)
                i += 1

        if not outputs.preempted_reqs:
            while self.waiting and len(self.running) < self.max_num_seqs:
                req = self.waiting[0]
                if not self.block_manager.can_allocate(req.seq_id, req.total_len):
                    needed_blocks = math.ceil(
                        req.total_len / self.block_manager.block_size
                    )
                    if needed_blocks > self.block_manager.num_blocks or not self.running:
                        raise RuntimeError(
                            f"单条请求 {req.seq_id} (长度 {req.total_len}) 超出总 KV Cache 容量"
                        )
                    break
                self.waiting.popleft()
                slots = self.block_manager.allocate_slots(req.seq_id, req.total_len)
                outputs.allocated_slots[req.seq_id] = slots
                req.status = SeqStatus.RUNNING
                self.running.append(req)
                outputs.prefill_reqs.append(req)
        return outputs

    def finish_completed(self, reqs: list[Request]) -> list[Request]:
        finished: list[Request] = []
        for req in reqs:
            if req.is_finished:
                req.status = SeqStatus.FINISHED
                self.block_manager.free_sequence(req.seq_id)
                self.running.remove(req)
                finished.append(req)
        return finished

