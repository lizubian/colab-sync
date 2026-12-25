"""
阶段 1.12：vLLM 风格 Automatic Prefix Caching（APC）物理块管理器。

核心机制：
1. 链式块哈希（Chained Block Hash）：仅对写满 block_size 的完整块算哈希，并链入前一块哈希，
   保证因果注意力下前缀不同时绝不会误命中。
2. 引用计数（ref_count）：多条活跃请求可并发共享同一物理块（ref_count >= 2）。
3. 延迟释放 + LRU 驱逐（Eviction）：ref_count 归零的已注册块先进入 LRU 队列等待复用复活，
   仅当物理块不足时按最久未用顺序淘汰并清理旧哈希。
4. 边界保护：即使整条 Prompt 全部命中缓存，也至少保留最后 1 个 token 未计算，
   确保模型至少执行一次前向计算以产出首位新 token 的 logits。
"""

from collections import OrderedDict, deque
import math


def compute_block_hashes(token_ids: list[int], block_size: int) -> list[int]:
    """
    为 token_ids 中所有完整填满 block_size 的逻辑块计算链式前缀哈希。
    尾部不足 block_size 的残块不参与哈希计算（因为残块内容仍会动态追加）。

    参数:
        token_ids: 序列的 token ID 列表
        block_size: 每个物理块容纳的 token 数

    返回:
        长度为 len(token_ids) // block_size 的链式哈希列表
    """
    if block_size <= 0:
        raise ValueError(f"block_size 必须为正整数，收到: {block_size}")

    num_full_blocks = len(token_ids) // block_size
    prev_hash: int | None = None
    hashes: list[int] = []

    # 逐块链式哈希：当前块哈希依赖前一块哈希，体现因果注意力的上下文依赖性
    for b in range(num_full_blocks):
        chunk = tuple(token_ids[b * block_size : (b + 1) * block_size])
        cur_hash = hash((prev_hash, chunk))
        hashes.append(cur_hash)
        prev_hash = cur_hash

    return hashes


class PrefixCacheBlockManager:
    """
    支持 Automatic Prefix Caching（APC）的分页物理块管理器。

    核心数据结构:
        never_used_blocks: 未绑定前缀哈希的“干净空闲块”队列
        evictable_blocks: ref_count == 0 但保留了有效 KV 哈希的 LRU 队列（队头最老、队尾最新）
        hash_to_block_id: 链式块哈希 -> 物理块 ID（支持活跃共享与释放后复活）
        block_hashes: 物理块 ID -> 当前绑定的块哈希（未注册为 None）
        ref_counts: 物理块 ID -> 当前活跃引用计数
        block_tables: seq_id -> 该序列占用的物理块 ID 列表（页表）
        seq_lens: seq_id -> 该序列在 KV Cache 中已分配的逻辑 token 总数
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError(
                f"num_blocks ({num_blocks}) 和 block_size ({block_size}) 必须为正整数"
            )
        self.num_blocks: int = num_blocks
        self.block_size: int = block_size

        self.never_used_blocks: deque[int] = deque(range(num_blocks))
        self.evictable_blocks: OrderedDict[int, None] = OrderedDict()

        self.hash_to_block_id: dict[int, int] = {}
        self.block_hashes: list[int | None] = [None] * num_blocks
        self.ref_counts: list[int] = [0] * num_blocks

        self.block_tables: dict[int, list[int]] = {}
        self.seq_lens: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        """总可用物理块数 = 从未用过的干净块 + 可按 LRU 驱逐的缓存块。"""
        return len(self.never_used_blocks) + len(self.evictable_blocks)

    def _alloc_one_physical_block(self) -> int:
        """
        申请 1 个物理块：优先使用干净块；无干净块时从 evictable_blocks 队头按 LRU 驱逐最老缓存块。
        """
        # 步骤 1：优先分配从未缓存前缀的干净块，尽可能保留已有缓存
        if self.never_used_blocks:
            block_id = self.never_used_blocks.popleft()
        # 步骤 2：无干净块时，从 LRU 队头驱逐最久未用的缓存块并解除其旧哈希映射
        elif self.evictable_blocks:
            block_id, _ = self.evictable_blocks.popitem(last=False)
            old_hash = self.block_hashes[block_id]
            if old_hash is not None and self.hash_to_block_id.get(old_hash) == block_id:
                del self.hash_to_block_id[old_hash]
            self.block_hashes[block_id] = None
        else:
            raise RuntimeError("OOM: 无可用物理块")

        # 步骤 3：新分配的块引用计数置 1
        self.ref_counts[block_id] = 1
        return block_id

    def match_and_allocate_prefix(self, seq_id: int, prompt_ids: list[int]) -> int:
        """
        在请求进入运行队列前，尝试匹配最长公共前缀缓存块，并将命中块直接挂入页表。

        参数:
            seq_id: 请求 ID
            prompt_ids: 当前序列已有的完整 token ID 列表（支持新 Prompt 及抢占重算序列）

        返回:
            命中的前缀 token 总数（可直接设为 req.num_computed_tokens 以跳过重复 Prefill）
        """
        # 步骤 1：边界保护——至少留出最后 1 个 token 给模型前向产出 logits，因此只对 prompt_ids[:-1] 做整块匹配
        if len(prompt_ids) <= self.block_size:
            return 0

        prefix_hashes = compute_block_hashes(prompt_ids[:-1], self.block_size)

        # 步骤 2：从第 0 块开始顺序匹配，遇到首个未命中块立即停止（前缀必须连续）
        matched_blocks: list[int] = []
        for h in prefix_hashes:
            block_id = self.hash_to_block_id.get(h)
            if block_id is None:
                break

            # 若该块正处于可驱逐 LRU 队列（ref_count == 0），立刻移出实现“缓存复活”
            if self.ref_counts[block_id] == 0:
                _ = self.evictable_blocks.pop(block_id, None)

            self.ref_counts[block_id] += 1
            matched_blocks.append(block_id)

        # 步骤 3：将命中的物理块写入该序列的页表，并推进已分配逻辑长度
        if matched_blocks:
            self.block_tables[seq_id] = matched_blocks
            self.seq_lens[seq_id] = len(matched_blocks) * self.block_size

        return len(matched_blocks) * self.block_size

    def can_allocate(self, seq_id: int, num_tokens: int) -> bool:
        """判断当前可用物理块（干净块 + 可驱逐块）是否足够为 seq_id 再追加 num_tokens 个槽位。"""
        if num_tokens < 0:
            raise ValueError(f"num_tokens 不能为负数: {num_tokens}")
        old_len = self.seq_lens.get(seq_id, 0)
        existing_blocks = len(self.block_tables.get(seq_id, []))
        needed_blocks = math.ceil((old_len + num_tokens) / self.block_size)
        return (needed_blocks - existing_blocks) <= self.num_free_blocks

    def allocate_slots(self, seq_id: int, num_tokens: int) -> list[tuple[int, int]]:
        """
        为未命中的新 token 分配物理槽位，返回 [(phys_block_id, offset), ...] 列表。
        """
        if num_tokens < 0:
            raise ValueError(f"num_tokens 不能为负数: {num_tokens}")
        old_len = self.seq_lens.get(seq_id, 0)
        existing_blocks = len(self.block_tables.get(seq_id, []))
        new_len = old_len + num_tokens
        needed_blocks = math.ceil(new_len / self.block_size)
        extra_blocks = needed_blocks - existing_blocks
        if extra_blocks > self.num_free_blocks:
            raise RuntimeError("OOM: 无可用物理块")

        # 步骤 1：按需申请新增物理块并追加到该序列页表
        table = self.block_tables.setdefault(seq_id, [])
        for _ in range(extra_blocks):
            table.append(self._alloc_one_physical_block())

        # 步骤 2：将逻辑位置 [old_len, new_len) 映射为物理槽位 (物理块 ID, 块内偏移)
        slots = [
            (table[pos // self.block_size], pos % self.block_size)
            for pos in range(old_len, new_len)
        ]
        self.seq_lens[seq_id] = new_len
        return slots

    def register_full_blocks(self, seq_id: int, computed_token_ids: list[int]) -> None:
        """
        当序列完成一次前向计算并将 KV 写入物理池后，将新填满的完整块注册进全局前缀哈希表。
        注意：必须在模型前向写完真实 KV 之后调用，避免其他请求读到未写入的脏块。
        """
        table = self.block_tables[seq_id]
        hashes = compute_block_hashes(computed_token_ids, self.block_size)

        # 仅登记尚未绑定哈希且全局表未记录的满块（避免并发冷启动时重复覆盖）
        for block_idx, h in enumerate(hashes):
            phys_id = table[block_idx]
            if self.block_hashes[phys_id] is None and h not in self.hash_to_block_id:
                self.block_hashes[phys_id] = h
                self.hash_to_block_id[h] = phys_id

    def free_sequence(self, seq_id: int) -> None:
        """
        释放序列持有的所有物理块引用（用于请求结束、抢占或调度失败回滚）。
        引用归零且带有效哈希的块进入 LRU 队尾保留缓存；未填满的残块直接回收到干净队列。
        """
        if seq_id not in self.block_tables:
            return

        table = self.block_tables.pop(seq_id)
        del self.seq_lens[seq_id]

        for block_id in table:
            self.ref_counts[block_id] -= 1
            if self.ref_counts[block_id] == 0:
                if self.block_hashes[block_id] is not None:
                    # 保留哈希映射，放入 LRU 队尾等待后续请求复活命中
                    self.evictable_blocks[block_id] = None
                else:
                    # 未注册哈希的残块没有复用价值，直接归还干净块队列
                    self.never_used_blocks.append(block_id)


# 统一别名，供 KV Cache 和调度器使用
BlockManager = PrefixCacheBlockManager


def run_tests() -> None:
    """运行 PrefixCacheBlockManager 自带的 4 项核心场景验收单测。"""
    print("=" * 68)
    print("开始运行阶段 1.12 验收单测（vLLM Automatic Prefix Caching）...")
    print("=" * 68)

    # --- Test 1: 链式哈希的上下文敏感性 ---
    h_a = compute_block_hashes([1, 2, 3, 4, 10, 20, 30, 40, 99], block_size=4)
    h_b = compute_block_hashes([1, 2, 3, 5, 10, 20, 30, 40, 99], block_size=4)
    assert len(h_a) == 2, f"9 个 token 按 block_size=4 应只有 2 个完整块哈希，实际 {len(h_a)}"
    assert h_a[0] != h_b[0], "前缀不同，第 0 块哈希必须不同"
    assert h_a[1] != h_b[1], "虽然第 1 块内容都是 [10,20,30,40]，但前面不同，链式哈希必须不同！"
    print("[PASS] Test 1: 链式块哈希正确（仅算完整块，且严格依赖历史前缀）")

    # --- Test 2: 并发共享（ref_count == 2）+ 跳过前缀计算 ---
    mgr = PrefixCacheBlockManager(num_blocks=6, block_size=4)
    sys_prompt = [100, 101, 102, 103, 104, 105, 106, 107]  # 8 tokens = 2 full blocks
    req1_prompt = sys_prompt + [1, 2, 3]                   # 11 tokens (需 3 块)
    req2_prompt = sys_prompt + [9, 8, 7, 6]                # 12 tokens (前 2 块与 req1 完全相同!)

    hit1 = mgr.match_and_allocate_prefix(seq_id=1, prompt_ids=req1_prompt)
    assert hit1 == 0
    _ = mgr.allocate_slots(seq_id=1, num_tokens=len(req1_prompt))
    mgr.register_full_blocks(seq_id=1, computed_token_ids=req1_prompt)
    assert mgr.num_free_blocks == 3

    hit2 = mgr.match_and_allocate_prefix(seq_id=2, prompt_ids=req2_prompt)
    assert hit2 == 8, f"Req 2 应命中 8 个前缀 token，实际命中 {hit2}"
    _ = mgr.allocate_slots(seq_id=2, num_tokens=len(req2_prompt) - hit2)
    mgr.register_full_blocks(seq_id=2, computed_token_ids=req2_prompt)

    shared_b0, shared_b1 = mgr.block_tables[1][0], mgr.block_tables[1][1]
    assert mgr.block_tables[2][:2] == [shared_b0, shared_b1], "Req 2 必须与 Req 1 指向完全相同的物理块！"
    assert mgr.ref_counts[shared_b0] == 2 and mgr.ref_counts[shared_b1] == 2, "共享块引用计数应为 2"
    assert mgr.num_free_blocks == 2, f"共享 2 块后应还剩 2 个空闲块，实际剩余 {mgr.num_free_blocks}"
    print(
        f"[PASS] Test 2: 活跃前缀共享正确（Req 2 命中 {hit2}/12 token，"
        + f"共享物理块 [{shared_b0}, {shared_b1}]，ref_count=2）"
    )

    # --- Test 3: 延迟释放复活（Resurrection）+ LRU 驱逐淘汰 ---
    mgr.free_sequence(seq_id=1)
    assert mgr.ref_counts[shared_b0] == 1, "仅释放 Req 1 时，共享块 ref_count 应降为 1（不可驱逐）"
    mgr.free_sequence(seq_id=2)
    assert mgr.ref_counts[shared_b0] == 0 and mgr.num_free_blocks == 6

    req3_prompt = sys_prompt + [55, 66]
    hit3 = mgr.match_and_allocate_prefix(seq_id=3, prompt_ids=req3_prompt)
    assert hit3 == 8, f"Req 3 应从 LRU 缓存中复活命中 8 个 token，实际 {hit3}"
    assert mgr.block_tables[3] == [shared_b0, shared_b1]
    assert mgr.ref_counts[shared_b0] == 1 and shared_b0 not in mgr.evictable_blocks
    mgr.free_sequence(seq_id=3)
    assert mgr.num_free_blocks == 6

    unrelated = list(range(1000, 1024))
    hit4 = mgr.match_and_allocate_prefix(seq_id=4, prompt_ids=unrelated)
    assert hit4 == 0
    _ = mgr.allocate_slots(seq_id=4, num_tokens=24)
    assert mgr.num_free_blocks == 0
    assert compute_block_hashes(sys_prompt, 4)[0] not in mgr.hash_to_block_id, "被驱逐块的旧哈希必须清除！"
    mgr.free_sequence(seq_id=4)
    assert mgr.num_free_blocks == 6
    print("[PASS] Test 3: 缓存复活（Resurrection）与 LRU 驱逐淘汰全部正确")

    # --- Test 4: 整除块边界保护（Prompt 100% 命中时必须至少留 1 个未算 token） ---
    mgr2 = PrefixCacheBlockManager(num_blocks=6, block_size=4)
    exact_8 = [10, 11, 12, 13, 14, 15, 16, 17]
    _ = mgr2.allocate_slots(seq_id=10, num_tokens=8)
    mgr2.register_full_blocks(seq_id=10, computed_token_ids=exact_8)
    mgr2.free_sequence(seq_id=10)

    hit_exact = mgr2.match_and_allocate_prefix(seq_id=11, prompt_ids=exact_8)
    assert hit_exact == 4, f"8 token 整除命中时必须留至少 1 个 token，应命中 4 而不是 {hit_exact}！"
    print("[PASS] Test 4: 整除 Prompt 边界保护正确（保留最后一块计算 logits，不出现 0-token 死锁）")
    print("=" * 68)
    print("恭喜通关阶段 1.12！你已集齐 vLLM V1 完整控制面（Paged + Chunked + Prefix Caching）。")


if __name__ == "__main__":
    run_tests()
