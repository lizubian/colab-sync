import unittest

from colab_sync.kvcache import BlockManager
from colab_sync.scheduler import ContinuousBatchingScheduler, Request, SeqStatus


class TestScheduler(unittest.TestCase):
    def test_prefill_oom_raises_instead_of_infinite_loop(self) -> None:
        bm = BlockManager(num_blocks=2, block_size=4)
        sched = ContinuousBatchingScheduler(bm, max_num_seqs=2)
        req = Request(seq_id=1, prompt="long", prompt_ids=list(range(10)), max_new_tokens=3)
        sched.add_request(req)
        with self.assertRaises(RuntimeError):
            sched.schedule()

    def test_zero_max_new_tokens_marked_finished_immediately(self) -> None:
        bm = BlockManager(num_blocks=4, block_size=4)
        sched = ContinuousBatchingScheduler(bm, max_num_seqs=2)
        req = Request(seq_id=1, prompt="hi", prompt_ids=[1, 2], max_new_tokens=0)
        sched.add_request(req)
        self.assertEqual(req.status, SeqStatus.FINISHED)
        self.assertFalse(sched.has_unfinished_requests())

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

    def test_preemption_and_resume(self) -> None:
        # 3 blocks * 4 tokens = 12 capacity
        bm = BlockManager(num_blocks=3, block_size=4)
        sched = ContinuousBatchingScheduler(bm, max_num_seqs=2)

        r1 = Request(seq_id=1, prompt="a", prompt_ids=[1, 2, 3, 4], max_new_tokens=2)
        r2 = Request(seq_id=2, prompt="b", prompt_ids=[5, 6, 7, 8], max_new_tokens=2)
        sched.add_request(r1)
        sched.add_request(r2)

        # Step 1: both prefill (uses 2 blocks, 1 free)
        out1 = sched.schedule()
        self.assertEqual([r.seq_id for r in out1.prefill_reqs], [1, 2])
        r1.output_ids.append(10)
        r2.output_ids.append(20)
        sched.finish_completed(out1.prefill_reqs)

        # Step 2: r1 takes last free block; r2 cannot allocate -> preempted!
        out2 = sched.schedule()
        self.assertEqual([r.seq_id for r in out2.decode_reqs], [1])
        self.assertEqual([r.seq_id for r in out2.preempted_reqs], [2])
        self.assertEqual(r2.status, SeqStatus.WAITING)

        # r1 finishes and frees its 2 blocks
        r1.output_ids.append(11)
        finished = sched.finish_completed(out2.decode_reqs)
        self.assertEqual([r.seq_id for r in finished], [1])
        self.assertEqual(bm.num_free_blocks, 3)

        # Step 3: r2 resumes via recompute prefill (total_len=5 -> 2 blocks)
        out3 = sched.schedule()
        self.assertEqual([r.seq_id for r in out3.prefill_reqs], [2])
        self.assertEqual(len(out3.allocated_slots[2]), 5)
        r2.output_ids.append(21)
        sched.finish_completed(out3.prefill_reqs)
        self.assertEqual(bm.num_free_blocks, 3)
        self.assertFalse(sched.has_unfinished_requests())

    def test_decode_single_seq_oom_raises(self) -> None:
        bm = BlockManager(num_blocks=1, block_size=4)
        sched = ContinuousBatchingScheduler(bm, max_num_seqs=1)
        r1 = Request(seq_id=1, prompt="a", prompt_ids=[1, 2, 3, 4], max_new_tokens=3)
        sched.add_request(r1)
        out1 = sched.schedule()
        self.assertEqual(len(out1.prefill_reqs), 1)
        r1.output_ids.append(10)
        with self.assertRaises(RuntimeError):
            sched.schedule()


if __name__ == "__main__":
    unittest.main()
