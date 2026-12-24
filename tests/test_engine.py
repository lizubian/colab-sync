import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from colab_sync.engine import MiniLLMEngine
from colab_sync.sampler import SamplingParams


class DummyTokenizer:
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [10 + (ord(c) % 50) for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


def _make_tiny_qwen(dtype: torch.dtype = torch.float32) -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=100,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    return Qwen2ForCausalLM(cfg).to(dtype=dtype).eval()


class TestMiniLLMEngine(unittest.TestCase):
    def test_exact_alignment_with_hf_generate_fp32(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()
        prompt = "hello world"
        gen_len = 8

        input_ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
        with torch.inference_mode():
            hf_out = model.generate(
                input_ids=input_ids,
                max_new_tokens=gen_len,
                do_sample=False,
                repetition_penalty=1.0,
                eos_token_id=None,
            )
        expected = hf_out[0, input_ids.shape[1] :].tolist()

        # Default MiniLLMEngine should use greedy decoding and match HF 100%
        engine = MiniLLMEngine(model, tok, num_blocks=16, block_size=4, max_num_seqs=2)
        req = engine.submit_request(prompt, max_new_tokens=gen_len, stop_on_eos=False)
        engine.run_to_completion(verbose=False)

        self.assertEqual(req.output_ids, expected)
        self.assertEqual(engine.kv_cache.manager.num_free_blocks, 16)

    def test_exact_alignment_with_hf_generate_bfloat16(self) -> None:
        model = _make_tiny_qwen(torch.bfloat16)
        tok = DummyTokenizer()
        prompt = "bf16 test"
        gen_len = 6

        input_ids = torch.tensor([tok.encode(prompt)], dtype=torch.long)
        with torch.inference_mode():
            hf_out = model.generate(
                input_ids=input_ids,
                max_new_tokens=gen_len,
                do_sample=False,
                repetition_penalty=1.0,
                eos_token_id=None,
            )
        expected = hf_out[0, input_ids.shape[1] :].tolist()

        engine = MiniLLMEngine(model, tok, num_blocks=16, block_size=4, max_num_seqs=2)
        req = engine.submit_request(prompt, max_new_tokens=gen_len, stop_on_eos=False)
        engine.run_to_completion(verbose=False)

        self.assertEqual(req.output_ids, expected)
        self.assertEqual(engine.kv_cache.manager.num_free_blocks, 16)

    def test_continuous_batching_and_preemption_equivalence(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()

        # Baseline without preemption
        e_ref = MiniLLMEngine(model, tok, num_blocks=20, block_size=4, max_num_seqs=2)
        r1_ref = e_ref.submit_request("abcd", max_new_tokens=6, stop_on_eos=False)
        r2_ref = e_ref.submit_request("efgh", max_new_tokens=6, stop_on_eos=False)
        r3_ref = e_ref.submit_request("ijk", max_new_tokens=4, stop_on_eos=False)
        e_ref.run_to_completion(verbose=False)

        # Tight KV cache forcing preemption
        e_tight = MiniLLMEngine(model, tok, num_blocks=3, block_size=4, max_num_seqs=2)
        r1_t = e_tight.submit_request("abcd", max_new_tokens=6, stop_on_eos=False)
        r2_t = e_tight.submit_request("efgh", max_new_tokens=6, stop_on_eos=False)
        r3_t = e_tight.submit_request("ijk", max_new_tokens=4, stop_on_eos=False)

        preemptions = 0
        while e_tight.scheduler.has_unfinished_requests():
            sched, _ = e_tight.step()
            preemptions += len(sched.preempted_reqs)

        self.assertGreater(preemptions, 0)
        self.assertEqual(r1_t.output_ids, r1_ref.output_ids)
        self.assertEqual(r2_t.output_ids, r2_ref.output_ids)
        self.assertEqual(r3_t.output_ids, r3_ref.output_ids)
        self.assertEqual(e_tight.kv_cache.manager.num_free_blocks, 3)

    def test_per_request_sampling_params(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()

        # Engine defaults to stochastic, but req1 overrides to greedy
        engine = MiniLLMEngine(
            model,
            tok,
            num_blocks=16,
            block_size=4,
            max_num_seqs=2,
            sampling_params=SamplingParams(temperature=0.8, top_k=5, top_p=0.9),
        )
        greedy = SamplingParams(temperature=0.0, repetition_penalty=1.0)
        req1 = engine.submit_request(
            "abc", max_new_tokens=4, stop_on_eos=False, sampling_params=greedy
        )
        req2 = engine.submit_request("abc", max_new_tokens=4, stop_on_eos=False)
        engine.run_to_completion(verbose=False)

        # Verify req1 matches deterministic HF greedy output
        input_ids = torch.tensor([tok.encode("abc")], dtype=torch.long)
        with torch.inference_mode():
            hf_out = model.generate(
                input_ids=input_ids,
                max_new_tokens=4,
                do_sample=False,
                repetition_penalty=1.0,
                eos_token_id=None,
            )
        self.assertEqual(req1.output_ids, hf_out[0, input_ids.shape[1] :].tolist())
        self.assertEqual(len(req2.output_ids), 4)
        self.assertEqual(engine.kv_cache.manager.num_free_blocks, 16)

    def test_edge_cases(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()
        engine = MiniLLMEngine(
            model, tok, num_blocks=2, block_size=4, max_num_seqs=2, max_seq_len=10
        )

        # max_new_tokens = 0 produces 0 output tokens and never schedules
        r_zero = engine.submit_request("abc", max_new_tokens=0, stop_on_eos=False)
        res = engine.run_to_completion(verbose=False)
        self.assertEqual(r_zero.output_ids, [])
        self.assertEqual(res[r_zero.seq_id], "")
        self.assertEqual(engine.kv_cache.manager.num_free_blocks, 2)

        # Negative max_new_tokens
        with self.assertRaises(ValueError):
            engine.submit_request("abc", max_new_tokens=-1)

        # Empty prompt
        with self.assertRaises(ValueError):
            engine.submit_request("", max_new_tokens=2)

        # Prompt exceeding max_seq_len
        with self.assertRaises(ValueError):
            engine.submit_request("a" * 11, max_new_tokens=2)

        # Prompt exceeding total KV cache capacity raises RuntimeError instead of hanging
        engine.submit_request("a" * 9, max_new_tokens=2, stop_on_eos=False)
        with self.assertRaises(RuntimeError):
            engine.run_to_completion(verbose=False)

    def test_runtime_exceeding_max_seq_len_raises_value_error(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()
        engine = MiniLLMEngine(
            model, tok, num_blocks=8, block_size=4, max_num_seqs=1, max_seq_len=6
        )
        engine.submit_request("abcd", max_new_tokens=5, stop_on_eos=False)
        with self.assertRaises(ValueError):
            engine.run_to_completion(verbose=False)


if __name__ == "__main__":
    unittest.main()
