import unittest

import torch
import torch.nn.functional as F

from colab_sync.sampler import (
    Sampler,
    SamplingParams,
    apply_repetition_penalty,
    apply_top_k,
    apply_top_p,
)


class TestSampler(unittest.TestCase):
    def test_repetition_penalty_sign_and_dedup(self) -> None:
        raw = torch.tensor([4.0, 2.0, -3.0, 5.0])
        out = apply_repetition_penalty(raw.clone(), [0, 0, 0, 2], penalty=2.0)
        expected = torch.tensor([2.0, 2.0, -6.0, 5.0])
        self.assertTrue(torch.allclose(out, expected))

    def test_repetition_penalty_invalid_raises(self) -> None:
        raw = torch.tensor([1.0, 2.0])
        with self.assertRaises(ValueError):
            _ = apply_repetition_penalty(raw.clone(), [0], penalty=0.0)
        with self.assertRaises(ValueError):
            _ = apply_repetition_penalty(raw.clone(), [0], penalty=-1.5)

    def test_top_k(self) -> None:
        raw = torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0])
        out = apply_top_k(raw.clone(), top_k=2)
        kept = [int(i.item()) for i in torch.isfinite(out).nonzero(as_tuple=True)[0]]
        self.assertEqual(kept, [1, 4])

        # Disabled when <= 0 or >= vocab
        self.assertTrue(torch.equal(apply_top_k(raw.clone(), top_k=-1), raw))
        self.assertTrue(torch.equal(apply_top_k(raw.clone(), top_k=5), raw))

    def test_top_p_regular_and_single_dominant_token(self) -> None:
        probs = torch.tensor([0.50, 0.30, 0.15, 0.05])
        out = apply_top_p(probs.log(), top_p=0.70)
        kept = [int(i.item()) for i in torch.isfinite(out).nonzero(as_tuple=True)[0]]
        self.assertEqual(kept, [0, 1])

        # First token prob already exceeds top_p -> must keep it without NaN
        probs_dom = torch.tensor([0.03, 0.95, 0.02])
        out_dom = apply_top_p(probs_dom.log(), top_p=0.50)
        kept_dom = [
            int(i.item()) for i in torch.isfinite(out_dom).nonzero(as_tuple=True)[0]
        ]
        self.assertEqual(kept_dom, [1])
        self.assertFalse(torch.isnan(F.softmax(out_dom, dim=-1)).any())

    def test_sampler_pipeline_and_non_mutation(self) -> None:
        logits = torch.tensor([10.0, 9.0, 1.0, -5.0])
        orig = logits.clone()

        tok = Sampler.sample(
            logits,
            token_history=[0],
            params=SamplingParams(temperature=0.0, repetition_penalty=1.5),
        )
        self.assertIsInstance(tok, int)
        self.assertEqual(tok, 1)
        self.assertTrue(torch.equal(logits, orig))

        gen = torch.Generator().manual_seed(42)
        counts = [0, 0, 0, 0]
        params = SamplingParams(temperature=0.8, top_k=2, top_p=0.95)
        for _ in range(500):
            t = Sampler.sample(logits, [], params=params, generator=gen)
            self.assertIsInstance(t, int)
            counts[t] += 1
        self.assertEqual(counts[2], 0)
        self.assertEqual(counts[3], 0)
        self.assertGreater(counts[0], counts[1])
        self.assertGreater(counts[1], 0)


if __name__ == "__main__":
    _ = unittest.main()
