import unittest

import torch

from colab_sync.block_manager import (
    BlockManager,
    PrefixCacheBlockManager,
    compute_block_hashes,
)
from colab_sync.kv_cache import (
    PagedKVCache,
    apply_rope,
    apply_rope_varlen,
    precompute_rope_freqs,
    repeat_kv,
    repeat_kv_3d,
)


class TestBlockManager(unittest.TestCase):
    def test_invalid_init(self) -> None:
        with self.assertRaises(ValueError):
            _ = BlockManager(num_blocks=0, block_size=4)
        with self.assertRaises(ValueError):
            _ = BlockManager(num_blocks=4, block_size=0)
        with self.assertRaises(ValueError):
            _ = compute_block_hashes([1, 2, 3, 4], block_size=0)

    def test_allocate_grow_and_free(self) -> None:
        mgr = BlockManager(num_blocks=3, block_size=4)
        self.assertEqual(mgr.num_free_blocks, 3)

        # Prefill 4 tokens -> exactly 1 block
        slots1 = mgr.allocate_slots(seq_id=1, num_tokens=4)
        self.assertEqual(len(slots1), 4)
        self.assertEqual(mgr.num_free_blocks, 2)
        self.assertEqual(slots1, [(0, 0), (0, 1), (0, 2), (0, 3)])

        # Decode 1 token -> allocates 2nd block
        slots2 = mgr.allocate_slots(seq_id=1, num_tokens=1)
        self.assertEqual(slots2, [(1, 0)])
        self.assertEqual(mgr.num_free_blocks, 1)

        # Decode 3 more tokens -> fits in existing 2nd block
        for expected_offset in (1, 2, 3):
            slots = mgr.allocate_slots(seq_id=1, num_tokens=1)
            self.assertEqual(slots, [(1, expected_offset)])
        self.assertEqual(mgr.num_free_blocks, 1)

        # Free and double-free safety
        mgr.free_sequence(seq_id=1)
        self.assertEqual(mgr.num_free_blocks, 3)
        mgr.free_sequence(seq_id=1)
        self.assertEqual(mgr.num_free_blocks, 3)

    def test_oom_and_negative_tokens(self) -> None:
        mgr = BlockManager(num_blocks=2, block_size=4)
        self.assertFalse(mgr.can_allocate(seq_id=1, num_tokens=9))
        with self.assertRaises(RuntimeError):
            _ = mgr.allocate_slots(seq_id=1, num_tokens=9)
        with self.assertRaises(ValueError):
            _ = mgr.can_allocate(seq_id=1, num_tokens=-1)
        with self.assertRaises(ValueError):
            _ = mgr.allocate_slots(seq_id=1, num_tokens=-1)

    def test_prefix_caching_sharing_resurrection_and_lru_eviction(self) -> None:
        # 1. 链式哈希上下文敏感性
        h_a = compute_block_hashes([1, 2, 3, 4, 10, 20, 30, 40, 99], block_size=4)
        h_b = compute_block_hashes([1, 2, 3, 5, 10, 20, 30, 40, 99], block_size=4)
        self.assertEqual(len(h_a), 2)
        self.assertNotEqual(h_a[0], h_b[0])
        self.assertNotEqual(h_a[1], h_b[1])

        # 2. 活跃并发共享（ref_count == 2）
        mgr = PrefixCacheBlockManager(num_blocks=4, block_size=4)
        sys_prompt = [100, 101, 102, 103, 104, 105, 106, 107]  # 2 个满块
        req1 = sys_prompt + [1, 2]
        req2 = sys_prompt + [9, 8, 7]

        self.assertEqual(mgr.match_and_allocate_prefix(1, req1), 0)
        _ = mgr.allocate_slots(1, len(req1))
        mgr.register_full_blocks(1, req1)
        self.assertEqual(mgr.num_free_blocks, 1)

        hit2 = mgr.match_and_allocate_prefix(2, req2)
        self.assertEqual(hit2, 8)
        _ = mgr.allocate_slots(2, len(req2) - hit2)
        self.assertEqual(mgr.block_tables[2][:2], mgr.block_tables[1][:2])
        b0, b1 = mgr.block_tables[1][:2]
        self.assertEqual(mgr.ref_counts[b0], 2)
        self.assertEqual(mgr.ref_counts[b1], 2)
        self.assertEqual(mgr.num_free_blocks, 0)

        # 3. 释放后进入 LRU 队列，新请求命中复活
        mgr.free_sequence(1)
        self.assertEqual(mgr.ref_counts[b0], 1)
        mgr.free_sequence(2)
        self.assertEqual(mgr.ref_counts[b0], 0)
        self.assertEqual(mgr.num_free_blocks, 4)

        hit3 = mgr.match_and_allocate_prefix(3, sys_prompt + [55])
        self.assertEqual(hit3, 8)
        self.assertEqual(mgr.block_tables[3], [b0, b1])
        self.assertNotIn(b0, mgr.evictable_blocks)
        mgr.free_sequence(3)

        # 4. 整除边界保护：prompt 刚好 2 个满块时最多命中 1 块，至少留 1 个未算 token
        hit_exact = mgr.match_and_allocate_prefix(4, sys_prompt)
        self.assertEqual(hit_exact, 4)
        mgr.free_sequence(4)

        # 5. LRU 驱逐淘汰并清理旧哈希
        _ = mgr.allocate_slots(5, 16)
        self.assertEqual(mgr.num_free_blocks, 0)
        self.assertNotIn(compute_block_hashes(sys_prompt, 4)[0], mgr.hash_to_block_id)
        mgr.free_sequence(5)
        self.assertEqual(mgr.num_free_blocks, 4)


class TestPagedKVCacheAndRope(unittest.TestCase):
    def test_write_and_read_across_non_contiguous_blocks(self) -> None:
        cache = PagedKVCache(
            num_layers=2,
            num_blocks=6,
            block_size=2,
            num_kv_heads=2,
            head_dim=4,
        )
        # Interleave seq 1 and seq 2 so physical blocks are non-contiguous
        s1_a = cache.manager.allocate_slots(1, 2)
        _ = cache.manager.allocate_slots(2, 2)
        s1_b = cache.manager.allocate_slots(1, 1)

        k_a = torch.arange(2 * 2 * 4, dtype=torch.float32).reshape(2, 2, 4)
        v_a = k_a + 100.0
        k_b = torch.arange(2 * 1 * 4, dtype=torch.float32).reshape(2, 1, 4) + 50.0
        v_b = k_b + 100.0

        cache.write_tokens(layer_idx=1, slots=s1_a, k_new=k_a, v_new=v_a)
        cache.write_tokens(layer_idx=1, slots=s1_b, k_new=k_b, v_new=v_b)

        k_out, v_out = cache.read_sequence(layer_idx=1, seq_id=1)
        self.assertTrue(torch.allclose(k_out, torch.cat([k_a, k_b], dim=1)))
        self.assertTrue(torch.allclose(v_out, torch.cat([v_a, v_b], dim=1)))

    def test_write_tokens_slot_mismatch_raises(self) -> None:
        cache = PagedKVCache(
            num_layers=1, num_blocks=2, block_size=4, num_kv_heads=2, head_dim=4
        )
        slots = cache.manager.allocate_slots(1, 2)
        k_bad = torch.zeros(2, 3, 4)
        v_bad = torch.zeros(2, 3, 4)
        with self.assertRaises(ValueError):
            cache.write_tokens(0, slots, k_bad, v_bad)

    def test_apply_rope_bounds_check(self) -> None:
        cos, sin = precompute_rope_freqs(head_dim=8, max_seq_len=16)
        x = torch.randn(1, 2, 4, 8)
        y = apply_rope(x, cos, sin, start_pos=12)
        self.assertEqual(y.shape, x.shape)

        with self.assertRaises(ValueError):
            _ = apply_rope(x, cos, sin, start_pos=13)
        with self.assertRaises(ValueError):
            _ = apply_rope(x, cos, sin, start_pos=-1)

    def test_apply_rope_varlen_matches_apply_rope_and_bounds(self) -> None:
        cos, sin = precompute_rope_freqs(head_dim=8, max_seq_len=16)
        # Seq A: len 3 at start_pos=2; Seq B: len 2 at start_pos=10
        x_a = torch.randn(3, 4, 8)
        x_b = torch.randn(2, 4, 8)
        x_flat = torch.cat([x_a, x_b], dim=0)
        positions = torch.tensor([2, 3, 4, 10, 11], dtype=torch.long)

        y_flat = apply_rope_varlen(x_flat, cos, sin, positions)
        y_a_ref = (
            apply_rope(x_a.transpose(0, 1).unsqueeze(0), cos, sin, start_pos=2)
            .squeeze(0)
            .transpose(0, 1)
        )
        y_b_ref = (
            apply_rope(x_b.transpose(0, 1).unsqueeze(0), cos, sin, start_pos=10)
            .squeeze(0)
            .transpose(0, 1)
        )
        self.assertTrue(torch.allclose(y_flat[:3], y_a_ref, atol=1e-6))
        self.assertTrue(torch.allclose(y_flat[3:], y_b_ref, atol=1e-6))

        with self.assertRaises(ValueError):
            _ = apply_rope_varlen(x_flat, cos, sin, torch.tensor([0, 1, 2, 3, 16]))
        with self.assertRaises(ValueError):
            _ = apply_rope_varlen(x_flat, cos, sin, torch.tensor([-1, 0, 1, 2, 3]))

    def test_repeat_kv_and_repeat_kv_3d(self) -> None:
        x = torch.randn(1, 2, 3, 4)
        self.assertIs(repeat_kv(x, 1), x)
        rep = repeat_kv(x, 3)
        self.assertEqual(rep.shape, (1, 6, 3, 4))
        self.assertTrue(torch.equal(rep[:, 0], x[:, 0]))
        self.assertTrue(torch.equal(rep[:, 2], x[:, 0]))
        self.assertTrue(torch.equal(rep[:, 3], x[:, 1]))

        x3 = x.squeeze(0)
        self.assertIs(repeat_kv_3d(x3, 1), x3)
        rep3 = repeat_kv_3d(x3, 3)
        self.assertEqual(rep3.shape, (6, 3, 4))
        self.assertTrue(torch.equal(rep3, rep.squeeze(0)))


if __name__ == "__main__":
    _ = unittest.main()
