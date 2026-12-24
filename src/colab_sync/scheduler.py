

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

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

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

