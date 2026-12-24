import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from colab_sync.engine import BatchedMiniEngine, MiniLLMEngine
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


class DummyChatTokenizer(DummyTokenizer):
    def __init__(self) -> None:
        self.last_messages: list[dict[str, str]] | None = None
        self.last_add_special_tokens: bool | None = None

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        self.last_messages = messages
        parts = [f"<{m['role']}>{m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "|".join(parts)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        self.last_add_special_tokens = add_special_tokens
        return super().encode(text, add_special_tokens=add_special_tokens)


class TestBatchedMiniEngine(unittest.TestCase):
    def test_alias_backward_compat(self) -> None:
        self.assertIs(MiniLLMEngine, BatchedMiniEngine)

    def test_exact_alignment_with_hf_generate_chunked_fp32(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()
        prompt = "hello world!"  # 12 tokens -> split into 4 chunks when budget=3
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

        engine = BatchedMiniEngine(
            model,
            tok,
            num_blocks=16,
            block_size=4,
            max_num_seqs=2,
            max_num_batched_tokens=3,
            max_seq_len=64,
        )
        req = engine.submit_request(prompt, max_new_tokens=gen_len, stop_on_eos=False)

        # Verify multi-chunk prefill actually occurs (first 3 steps don't sample yet)
        sampled_steps = 0
        total_steps = 0
        while engine.scheduler.has_unfinished_requests():
            _, _, sampled = engine.step()
            total_steps += 1
            if sampled:
                sampled_steps += 1

        self.assertEqual(total_steps, 4 + (gen_len - 1))
        self.assertEqual(sampled_steps, gen_len)
        self.assertEqual(req.output_ids, expected)
        self.assertEqual(engine.kv_cache.manager.num_free_blocks, 16)

    def test_exact_alignment_with_hf_generate_chunked_bfloat16(self) -> None:
        model = _make_tiny_qwen(torch.bfloat16)
        tok = DummyTokenizer()
        prompt = "bf16 chunk"  # 10 tokens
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

        engine = BatchedMiniEngine(
            model,
            tok,
            num_blocks=16,
            block_size=4,
            max_num_seqs=2,
            max_num_batched_tokens=4,
            max_seq_len=64,
        )
        req = engine.submit_request(prompt, max_new_tokens=gen_len, stop_on_eos=False)
        engine.run_to_completion(verbose=False)

        self.assertEqual(req.output_ids, expected)
        self.assertEqual(engine.kv_cache.manager.num_free_blocks, 16)

    def test_mixed_decode_and_chunked_prefill_matches_unbatched(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()
        prompts = [
            ("abc", 6),
            ("defghijklmno", 5),
            ("pqrstuv", 4),
        ]

        # Full-prefill baseline
        e_ref = BatchedMiniEngine(
            model,
            tok,
            num_blocks=32,
            block_size=4,
            max_num_seqs=4,
            max_num_batched_tokens=64,
            max_seq_len=64,
        )
        ref_reqs = [
            e_ref.submit_request(p, max_new_tokens=n, stop_on_eos=False)
            for p, n in prompts
        ]
        e_ref.run_to_completion(verbose=False)

        # Heavy chunking + Decode/Prefill mixing (budget=4, max_num_seqs=2)
        e_mix = BatchedMiniEngine(
            model,
            tok,
            num_blocks=32,
            block_size=4,
            max_num_seqs=2,
            max_num_batched_tokens=4,
            max_seq_len=64,
        )
        mix_reqs = [
            e_mix.submit_request(p, max_new_tokens=n, stop_on_eos=False)
            for p, n in prompts
        ]
        e_mix.run_to_completion(verbose=False)

        for r_ref, r_mix in zip(ref_reqs, mix_reqs):
            self.assertEqual(r_mix.output_ids, r_ref.output_ids)
        self.assertEqual(e_mix.kv_cache.manager.num_free_blocks, 32)

    def test_preemption_with_chunked_recompute_equivalence(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()

        # Baseline without preemption
        e_ref = BatchedMiniEngine(
            model,
            tok,
            num_blocks=20,
            block_size=4,
            max_num_seqs=2,
            max_num_batched_tokens=6,
            max_seq_len=64,
        )
        r1_ref = e_ref.submit_request("abcd", max_new_tokens=6, stop_on_eos=False)
        r2_ref = e_ref.submit_request("efgh", max_new_tokens=6, stop_on_eos=False)
        r3_ref = e_ref.submit_request("ijk", max_new_tokens=4, stop_on_eos=False)
        e_ref.run_to_completion(verbose=False)

        # Tight KV cache forcing preemption + chunked recompute from num_computed_tokens=0
        e_tight = BatchedMiniEngine(
            model,
            tok,
            num_blocks=3,
            block_size=4,
            max_num_seqs=2,
            max_num_batched_tokens=6,
            max_seq_len=64,
        )
        r1_t = e_tight.submit_request("abcd", max_new_tokens=6, stop_on_eos=False)
        r2_t = e_tight.submit_request("efgh", max_new_tokens=6, stop_on_eos=False)
        r3_t = e_tight.submit_request("ijk", max_new_tokens=4, stop_on_eos=False)

        preemptions = 0
        while e_tight.scheduler.has_unfinished_requests():
            sched, _, _ = e_tight.step()
            preemptions += len(sched.preempted_reqs)

        self.assertGreater(preemptions, 0)
        self.assertEqual(r1_t.output_ids, r1_ref.output_ids)
        self.assertEqual(r2_t.output_ids, r2_ref.output_ids)
        self.assertEqual(r3_t.output_ids, r3_ref.output_ids)
        self.assertEqual(e_tight.kv_cache.manager.num_free_blocks, 3)

    def test_per_request_sampling_params_in_same_batch(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()

        # Engine uses stochastic sampling + repetition penalty; req1 overrides to greedy
        engine = BatchedMiniEngine(
            model,
            tok,
            num_blocks=16,
            block_size=4,
            max_num_seqs=2,
            max_num_batched_tokens=16,
            max_seq_len=64,
            sampling_params=SamplingParams(
                temperature=0.8, top_k=5, top_p=0.9, repetition_penalty=1.2
            ),
        )
        greedy = SamplingParams(temperature=0.0, repetition_penalty=1.0)
        req1 = engine.submit_request(
            "abc", max_new_tokens=5, stop_on_eos=False, sampling_params=greedy
        )
        req2 = engine.submit_request("abc", max_new_tokens=5, stop_on_eos=False)
        engine.run_to_completion(verbose=False)

        input_ids = torch.tensor([tok.encode("abc")], dtype=torch.long)
        with torch.inference_mode():
            hf_out = model.generate(
                input_ids=input_ids,
                max_new_tokens=5,
                do_sample=False,
                repetition_penalty=1.0,
                eos_token_id=None,
            )
        self.assertEqual(req1.output_ids, hf_out[0, input_ids.shape[1] :].tolist())
        self.assertEqual(len(req2.output_ids), 5)
        self.assertEqual(engine.kv_cache.manager.num_free_blocks, 16)

    def test_edge_cases(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()
        engine = BatchedMiniEngine(
            model,
            tok,
            num_blocks=2,
            block_size=4,
            max_num_seqs=2,
            max_num_batched_tokens=16,
            max_seq_len=10,
        )

        # max_new_tokens = 0 produces 0 tokens
        r_zero = engine.submit_request("abc", max_new_tokens=0, stop_on_eos=False)
        res = engine.run_to_completion(verbose=False)
        self.assertEqual(r_zero.output_ids, [])
        self.assertEqual(res[r_zero.seq_id], "")
        self.assertEqual(engine.kv_cache.manager.num_free_blocks, 2)

        with self.assertRaises(ValueError):
            engine.submit_request("abc", max_new_tokens=-1)
        with self.assertRaises(ValueError):
            engine.submit_request("", max_new_tokens=2)
        with self.assertRaises(ValueError):
            engine.submit_request("a" * 11, max_new_tokens=2)

        # Prompt exceeding KV cache capacity raises RuntimeError instead of hanging
        engine.submit_request("a" * 9, max_new_tokens=2, stop_on_eos=False)
        with self.assertRaises(RuntimeError):
            engine.run_to_completion(verbose=False)

    def test_runtime_exceeding_max_seq_len_raises_value_error(self) -> None:
        model = _make_tiny_qwen(torch.float32)
        tok = DummyTokenizer()
        engine = BatchedMiniEngine(
            model,
            tok,
            num_blocks=8,
            block_size=4,
            max_num_seqs=1,
            max_num_batched_tokens=4,
            max_seq_len=6,
        )
        engine.submit_request("abcd", max_new_tokens=5, stop_on_eos=False)
        with self.assertRaises(ValueError):
            engine.run_to_completion(verbose=False)

    def test_use_chat_template(self) -> None:
        model = _make_tiny_qwen(torch.float32)

        # Tokenizer without apply_chat_template should raise ValueError
        engine_no_tpl = BatchedMiniEngine(
            model, DummyTokenizer(), num_blocks=8, block_size=4, max_seq_len=64
        )
        with self.assertRaises(ValueError):
            engine_no_tpl.submit_request(
                "hi", max_new_tokens=2, use_chat_template=True
            )

        # Tokenizer with apply_chat_template formats messages and encodes with add_special_tokens=False
        chat_tok = DummyChatTokenizer()
        engine = BatchedMiniEngine(
            model,
            chat_tok,
            num_blocks=16,
            block_size=4,
            max_num_batched_tokens=8,
            max_seq_len=64,
        )
        req = engine.submit_request(
            "hi",
            max_new_tokens=3,
            stop_on_eos=False,
            use_chat_template=True,
            system_prompt="be brief",
        )
        self.assertEqual(req.prompt, "hi")
        self.assertEqual(
            chat_tok.last_messages,
            [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
            ],
        )
        self.assertFalse(chat_tok.last_add_special_tokens)
        self.assertGreater(len(req.prompt_ids), len("hi"))

        engine.run_to_completion(verbose=False)
        self.assertEqual(len(req.output_ids), 3)
        self.assertEqual(engine.kv_cache.manager.num_free_blocks, 16)


if __name__ == "__main__":
    unittest.main()
