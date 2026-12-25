import unittest

from colab_sync.block_manager import BlockManager
from colab_sync.request import Request, SeqStatus
from colab_sync.scheduler import ChunkedScheduler


class TestChunkedScheduler(unittest.TestCase):
    def test_invalid_init(self) -> None:
        bm = BlockManager(num_blocks=4, block_size=4)
        with self.assertRaises(ValueError):
            _ = ChunkedScheduler(bm, max_num_seqs=0, max_num_batched_tokens=8)
        with self.assertRaises(ValueError):
            _ = ChunkedScheduler(bm, max_num_seqs=2, max_num_batched_tokens=0)

    def test_multi_eos_token_ids(self) -> None:
        req = Request(
            seq_id=1,
            prompt="hi",
            prompt_ids=[1, 2],
            max_new_tokens=10,
            eos_token_id={151645, 151643},
        )
        req.output_ids.append(42)
        self.assertFalse(req.is_finished)
        req.output_ids.append(151643)
        self.assertTrue(req.is_finished)

    def test_chunked_prefill_and_decode_mixing(self) -> None:
        bm = BlockManager(num_blocks=10, block_size=4)
        sched = ChunkedScheduler(bm, max_num_seqs=2, max_num_batched_tokens=4)

        # Req 1: 3-token prompt; Req 2: 6-token prompt
        r1 = Request(seq_id=1, prompt="short", prompt_ids=[1, 2, 3], max_new_tokens=2)
        r2 = Request(
            seq_id=2, prompt="longer", prompt_ids=[4, 5, 6, 7, 8, 9], max_new_tokens=1
        )
        sched.add_request(r1)
        sched.add_request(r2)

        # Step 1: budget=4 -> r1 gets 3 tokens (full prefill), r2 gets remaining 1 token (chunk 1)
        out1 = sched.schedule()
        self.assertEqual(
            [(it.req.seq_id, it.num_tokens) for it in out1.scheduled_items],
            [(1, 3), (2, 1)],
        )
        self.assertEqual(out1.total_batched_tokens, 4)
        r1.num_computed_tokens += 3
        r2.num_computed_tokens += 1
        r1.output_ids.append(10)

        # Step 2: budget=4 -> r1 decodes 1 token, r2 gets 3 more tokens (chunk 2: computed 1->4)
        out2 = sched.schedule()
        self.assertEqual(
            [(it.req.seq_id, it.num_tokens) for it in out2.scheduled_items],
            [(1, 1), (2, 3)],
        )
        r1.num_computed_tokens += 1
        r2.num_computed_tokens += 3
        r1.output_ids.append(11)
        finished2 = sched.finish_completed([it.req for it in out2.scheduled_items])
        self.assertEqual([r.seq_id for r in finished2], [1])

        # Step 3: r2 finishes remaining 2 prompt tokens (4->6)
        out3 = sched.schedule()
        self.assertEqual(
            [(it.req.seq_id, it.num_tokens) for it in out3.scheduled_items], [(2, 2)]
        )
        r2.num_computed_tokens += 2
        r2.output_ids.append(20)
        finished3 = sched.finish_completed([it.req for it in out3.scheduled_items])
        self.assertEqual([r.seq_id for r in finished3], [2])
        self.assertEqual(bm.num_free_blocks, 10)

    def test_preemption_resets_num_computed_tokens(self) -> None:
        # 3 blocks * 4 tokens = 12 capacity
        bm = BlockManager(num_blocks=3, block_size=4)
        sched = ChunkedScheduler(bm, max_num_seqs=2, max_num_batched_tokens=8)

        r1 = Request(seq_id=1, prompt="a", prompt_ids=[1, 2, 3, 4], max_new_tokens=2)
        r2 = Request(seq_id=2, prompt="b", prompt_ids=[5, 6, 7, 8], max_new_tokens=2)
        sched.add_request(r1)
        sched.add_request(r2)

        # Step 1: both prefill (2 blocks used, 1 free)
        out1 = sched.schedule()
        self.assertEqual(
            [(it.req.seq_id, it.num_tokens) for it in out1.scheduled_items],
            [(1, 4), (2, 4)],
        )
        r1.num_computed_tokens += 4
        r2.num_computed_tokens += 4
        r1.output_ids.append(10)
        r2.output_ids.append(20)

        # Step 2: r1 allocates 3rd block; r2 has no free block -> preempted!
        out2 = sched.schedule()
        self.assertEqual([r.seq_id for r in out2.preempted_reqs], [2])
        self.assertEqual(r2.num_computed_tokens, 0)
        self.assertEqual(r2.num_uncomputed_tokens, 5)
        self.assertEqual(r2.status, SeqStatus.WAITING)

        r1.num_computed_tokens += 1
        r1.output_ids.append(11)
        _ = sched.finish_completed([it.req for it in out2.scheduled_items])
        self.assertEqual(bm.num_free_blocks, 3)

        # Step 3: r2 re-enters and must recompute all 5 tokens (4 prompt + 1 output)
        out3 = sched.schedule()
        self.assertEqual(
            [(it.req.seq_id, it.num_tokens) for it in out3.scheduled_items], [(2, 5)]
        )
        self.assertEqual(len(out3.scheduled_items[0].slots), 5)

    def test_waiting_prefix_hit_rollback_prevents_leak_and_false_oom(self) -> None:
        # 3 块 * 4 token：先预热块 0 = [1, 2, 3, 4]
        bm = BlockManager(num_blocks=3, block_size=4)
        sched = ChunkedScheduler(bm, max_num_seqs=2, max_num_batched_tokens=16)

        r_warm = Request(seq_id=1, prompt="w", prompt_ids=[1, 2, 3, 4, 5], max_new_tokens=1)
        sched.add_request(r_warm)
        _ = sched.schedule()
        r_warm.num_computed_tokens = 5
        bm.register_full_blocks(1, r_warm.all_token_ids[:5])
        r_warm.output_ids.append(99)
        _ = sched.finish_completed([r_warm])
        self.assertEqual(bm.num_free_blocks, 3)

        # r_run 占 2 块（块 1、块 2），剩余 1 块为缓存块 0
        # r_wait 命中块 0（4 tok）后仍需 2 个新块（8 tok），无法分配必须回滚！
        r_run = Request(
            seq_id=2,
            prompt="run",
            prompt_ids=[10, 11, 12, 13, 14, 15, 16, 17],
            max_new_tokens=3,
        )
        r_wait = Request(
            seq_id=3,
            prompt="wait",
            prompt_ids=[1, 2, 3, 4, 20, 21, 22, 23, 24, 25, 26, 27],
            max_new_tokens=1,
        )
        sched.add_request(r_run)
        sched.add_request(r_wait)

        out1 = sched.schedule()
        self.assertEqual([it.req.seq_id for it in out1.scheduled_items], [2])
        self.assertIn(r_wait, sched.waiting)
        # 关键断言：r_wait 回滚干净，ref_counts[0] 归零且未占住物理块
        self.assertEqual(r_wait.num_computed_tokens, 0)
        self.assertEqual(bm.ref_counts[0], 0)
        self.assertEqual(bm.num_free_blocks, 1)

        # Step 2: r_run 做 Decode 可以正常驱逐块 0，不触发假 OOM
        r_run.num_computed_tokens = 8
        r_run.output_ids.append(99)
        out2 = sched.schedule()
        self.assertEqual(
            [(it.req.seq_id, it.num_tokens) for it in out2.scheduled_items], [(2, 1)]
        )

    def test_decode_single_seq_oom_raises(self) -> None:
        bm = BlockManager(num_blocks=1, block_size=4)
        sched = ChunkedScheduler(bm, max_num_seqs=1, max_num_batched_tokens=8)
        r1 = Request(seq_id=1, prompt="a", prompt_ids=[1, 2, 3, 4], max_new_tokens=3)
        sched.add_request(r1)
        _ = sched.schedule()
        r1.num_computed_tokens = 4
        r1.output_ids.append(10)
        with self.assertRaises(RuntimeError):
            _ = sched.schedule()

    def test_waiting_oom_raises_instead_of_infinite_loop(self) -> None:
        bm = BlockManager(num_blocks=2, block_size=4)
        sched = ChunkedScheduler(bm, max_num_seqs=2, max_num_batched_tokens=16)
        r = Request(
            seq_id=1, prompt="too_long", prompt_ids=list(range(10)), max_new_tokens=2
        )
        sched.add_request(r)
        with self.assertRaises(RuntimeError):
            _ = sched.schedule()

    def test_zero_max_new_tokens_marked_finished_immediately(self) -> None:
        bm = BlockManager(num_blocks=4, block_size=4)
        sched = ChunkedScheduler(bm, max_num_seqs=2, max_num_batched_tokens=8)
        r = Request(seq_id=1, prompt="hi", prompt_ids=[1, 2], max_new_tokens=0)
        sched.add_request(r)
        self.assertEqual(r.status, SeqStatus.FINISHED)
        self.assertFalse(sched.has_unfinished_requests())


if __name__ == "__main__":
    _ = unittest.main()
