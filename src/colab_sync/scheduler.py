"""
基于 Token Budget 的 Chunked Prefill + Continuous Batching 混合调度器。

每拍调度分为两个阶段：
1. 阶段一（Running 优先）：正序遍历 running 队列，优先保障正在 Decode 或未算完 Chunked Prefill
   的请求推进；若物理块不足，则抢占队尾请求（释放其物理块并重置进度，退回 waiting 队首）。
2. 阶段二（Waiting 准入 + Prefix Caching）：若本拍未发生抢占且还有剩余并发槽位和 token 预算，
   对 waiting 队首尝试 Prefix Cache 最长前缀匹配，仅对未命中部分按剩余预算切块分配；
   若剩余块不足则完整回滚缓存引用，防止物理块泄漏。
"""

from collections import deque
from dataclasses import dataclass, field
import math

from colab_sync.block_manager import BlockManager
from colab_sync.request import Request, SeqStatus


@dataclass
class ScheduledItem:
    """单条请求在本拍拿到的调度份额与物理槽位。"""

    req: Request
    num_tokens: int               # 本拍给该请求分配的计算 token 数（Decode 为 1，Chunked Prefill 为 k）
    slots: list[tuple[int, int]]  # 本拍新分配的物理槽位 [(phys_block_id, offset), ...]


@dataclass
class ChunkedSchedulerOutputs:
    """单拍调度的输出结果，包含本次打包前向的条目以及被抢占回退的请求。"""

    scheduled_items: list[ScheduledItem] = field(default_factory=list)
    preempted_reqs: list[Request] = field(default_factory=list)

    @property
    def total_batched_tokens(self) -> int:
        """本拍送入前向计算的扁平 Batch 总 token 数 T。"""
        return sum(item.num_tokens for item in self.scheduled_items)


class ChunkedScheduler:
    """
    支持 Chunked Prefill、抢占重算（Preemption）与 Automatic Prefix Caching 的调度器。

    参数:
        block_manager: 带前缀缓存的物理块管理器
        max_num_seqs: 最大同时运行（running）的请求并发数
        max_num_batched_tokens: 单拍前向计算允许打包的最大 token 预算
    """

    def __init__(
        self,
        block_manager: BlockManager,
        max_num_seqs: int,
        max_num_batched_tokens: int,
    ) -> None:
        if max_num_seqs <= 0 or max_num_batched_tokens <= 0:
            raise ValueError(
                f"max_num_seqs ({max_num_seqs}) 和 max_num_batched_tokens ({max_num_batched_tokens}) 必须为正整数"
            )
        self.block_manager: BlockManager = block_manager
        self.max_num_seqs: int = max_num_seqs
        self.max_num_batched_tokens: int = max_num_batched_tokens
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

    def add_request(self, req: Request) -> None:
        """提交新请求；若已满足结束条件（如 max_new_tokens=0）则直接标记完成不入队。"""
        if req.is_finished:
            req.status = SeqStatus.FINISHED
            return
        req.status = SeqStatus.WAITING
        self.waiting.append(req)

    def has_unfinished_requests(self) -> bool:
        """是否仍有排队中或运行中的未完成请求。"""
        return bool(self.waiting or self.running)

    def _preempt_last_running(self) -> Request:
        """
        抢占 running 队尾（最晚到达）的请求：
        释放其物理块引用、将已计算进度归零，并插回 waiting 队首以便下次优先恢复（FCFS）。
        """
        victim = self.running.pop()
        self.block_manager.free_sequence(victim.seq_id)
        victim.num_computed_tokens = 0
        victim.status = SeqStatus.WAITING
        self.waiting.appendleft(victim)
        return victim

    def schedule(self) -> ChunkedSchedulerOutputs:
        """
        在 max_num_batched_tokens 与物理块容量双重约束下，完成单拍混合调度。
        """
        outputs = ChunkedSchedulerOutputs()
        token_budget = self.max_num_batched_tokens

        # ======================================================================
        # 阶段一：优先调度 running 中的请求（覆盖 Decode 与未算完的 Chunked Prefill）
        # ======================================================================
        i = 0
        while i < len(self.running) and token_budget > 0:
            req = self.running[i]
            num_tokens = min(req.num_uncomputed_tokens, token_budget)

            # 若物理块不足，按 FCFS 倒序抢占队尾请求腾出空间；若仅剩自身仍不足则 OOM
            while not self.block_manager.can_allocate(req.seq_id, num_tokens):
                if len(self.running) > 1:
                    victim = self._preempt_last_running()
                    outputs.preempted_reqs.append(victim)
                    if victim is req:
                        break
                else:
                    raise RuntimeError(f"单条请求 {req.seq_id} 超出总 KV Cache 容量")

            # 确认 req 未被自己抢占后，正式分配物理槽位并扣减本拍 token 预算
            if i < len(self.running) and self.running[i] is req:
                slots = self.block_manager.allocate_slots(req.seq_id, num_tokens)
                outputs.scheduled_items.append(ScheduledItem(req, num_tokens, slots))
                token_budget -= num_tokens
                i += 1

        # ======================================================================
        # 阶段二：若本拍未发生抢占，用剩余并发槽位和 token 预算拉取 waiting 请求
        # ======================================================================
        if not outputs.preempted_reqs:
            while (
                self.waiting
                and len(self.running) < self.max_num_seqs
                and token_budget > 0
            ):
                req = self.waiting[0]

                # 步骤 1：尝试命中 Prefix Cache，命中的前缀直接跳过计算（含被抢占请求的已算前缀）
                hits = self.block_manager.match_and_allocate_prefix(
                    req.seq_id, prompt_ids=req.all_token_ids
                )
                req.num_computed_tokens = hits

                # 步骤 2：对未命中部分按剩余预算切块，并检查物理块是否足够
                num_tokens = min(req.num_uncomputed_tokens, token_budget)
                if not self.block_manager.can_allocate(req.seq_id, num_tokens):
                    # 关键回滚：释放刚才 match_and_allocate_prefix 占用的缓存块引用，防止泄漏
                    self.block_manager.free_sequence(req.seq_id)
                    req.num_computed_tokens = 0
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

                # 步骤 3：准入成功，从 waiting 移入 running 并分配未命中部分的物理槽位
                _ = self.waiting.popleft()
                slots = self.block_manager.allocate_slots(req.seq_id, num_tokens)
                req.status = SeqStatus.RUNNING
                self.running.append(req)
                outputs.scheduled_items.append(ScheduledItem(req, num_tokens, slots))
                token_budget -= num_tokens

        return outputs

    def finish_completed(self, reqs: list[Request]) -> list[Request]:
        """回收本拍已满足停止条件的请求，释放其物理块引用并移出 running 队列。"""
        finished: list[Request] = []
        for req in reqs:
            if req.is_finished:
                req.status = SeqStatus.FINISHED
                self.block_manager.free_sequence(req.seq_id)
                self.running.remove(req)
                finished.append(req)
        return finished
