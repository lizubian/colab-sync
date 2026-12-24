"""
阶段 1.11 实战：端到端 Batched Mini 推理引擎（Chunked Prefill + Ragged Batching + PagedKVCache + Sampler）

核心特性：
1. ChunkedScheduler 按 token_budget 混排 Decode 与 Chunked Prefill
2. Ragged Batching 将多条变长请求的 token 打平为 [T, hidden_size]，共享一次大矩阵乘（GEMM）
3. 复用真实 HuggingFace 权重层 + 自研 PagedKVCache + 变长 RoPE + 独立 Sampler
4. 端到端验证 Chunked Prefill 与 HuggingFace 官方 generate() 100% 逐 Token 对齐
"""

import math
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from colab_sync.kvcache import (
    PagedKVCache,
    apply_rope_varlen,
    precompute_rope_freqs,
    repeat_kv_3d,
)
from colab_sync.sampler import Sampler, SamplingParams
from colab_sync.scheduler import (
    ChunkedScheduler,
    ChunkedSchedulerOutputs,
    Request,
    ScheduledItem,
)

# 默认用 Qwen2.5-1.5B-Instruct，支持通过环境变量 MODEL_ID 指定其他模型名或本地路径（如 Google Drive 目录）
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")


class BatchedMiniEngine:
    """
    每拍只调用一次 _forward_batch()，把所有混排的 Decode + Chunked Prefill token
    打平为 [T, hidden_size]，所有 Linear / RMSNorm / RoPE / SwiGLU 共享一次大矩阵乘！
    """

    def __init__(
        self,
        hf_model,
        tokenizer,
        num_blocks: int = 64,
        block_size: int = 16,
        max_num_seqs: int = 4,
        max_num_batched_tokens: int = 256,
        max_seq_len: int = 512,
        sampling_params: SamplingParams | None = None,
    ):
        self.hf_model = hf_model.eval()
        self.tokenizer = tokenizer
        self.config = hf_model.config
        self.device = next(hf_model.parameters()).device
        self.dtype = next(hf_model.parameters()).dtype
        self.max_seq_len = max_seq_len
        self.max_num_batched_tokens = max_num_batched_tokens

        self.num_layers = self.config.num_hidden_layers
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = self.config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = getattr(
            self.config, "head_dim", self.config.hidden_size // self.num_heads
        )

        rope_params = getattr(self.config, "rope_parameters", None) or {}
        rope_theta = rope_params.get(
            "rope_theta", getattr(self.config, "rope_theta", 10000.0)
        )

        cos, sin = precompute_rope_freqs(self.head_dim, max_seq_len, theta=rope_theta)
        self.rope_cos = cos.to(device=self.device, dtype=self.dtype)
        self.rope_sin = sin.to(device=self.device, dtype=self.dtype)

        self.kv_cache = PagedKVCache(
            num_layers=self.num_layers,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=str(self.device),
        )
        self.scheduler = ChunkedScheduler(
            block_manager=self.kv_cache.manager,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        self._next_seq_id = 1
        self.all_requests: dict[int, Request] = {}

        # 默认贪心解码，保证与官方 generate(do_sample=False) 对齐；支持引擎级与请求级覆盖
        self.sampling_params = (
            sampling_params
            if sampling_params is not None
            else SamplingParams(temperature=0.0, repetition_penalty=1.0)
        )

    def _prepare_ragged_batch(
        self, items: list[ScheduledItem]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        list[tuple[int, int, int, list[tuple[int, int]]]],
        list[tuple[Request, int]],
    ]:
        """
        将多条不同长度的请求（Decode 长度 1 + Chunked Prefill 长度 k）打包成扁平的变长 Batch。

        返回:
            input_ids: LongTensor [T]
            positions: LongTensor [T]
            seq_meta: [(seq_id, batch_offset, q_len, slots), ...]
            sample_targets: [(req, 该请求最后一个 token 在扁平 Batch 中的下标), ...]
                            只有本拍算完最后一个 token（num_computed_tokens + num_tokens == total_len）
                            的请求才需要采样。
        """
        flat_ids: list[int] = []
        flat_pos: list[int] = []
        seq_meta: list[tuple[int, int, int, list[tuple[int, int]]]] = []
        sample_targets: list[tuple[Request, int]] = []
        offset = 0

        for item in items:
            req = item.req
            start_pos = req.num_computed_tokens
            q_len = item.num_tokens

            chunk_ids = req.all_token_ids[start_pos : start_pos + q_len]
            chunk_pos = list(range(start_pos, start_pos + q_len))

            flat_ids.extend(chunk_ids)
            flat_pos.extend(chunk_pos)
            seq_meta.append((req.seq_id, offset, q_len, item.slots))

            if start_pos + q_len == req.total_len:
                sample_targets.append((req, offset + q_len - 1))

            offset += q_len

        input_ids = torch.tensor(flat_ids, dtype=torch.long, device=self.device)
        positions = torch.tensor(flat_pos, dtype=torch.long, device=self.device)

        return input_ids, positions, seq_meta, sample_targets

    def _resolve_eos_token_ids(self) -> set[int] | None:
        eos_ids: set[int] = set()
        gen_cfg = getattr(self.hf_model, "generation_config", None)
        gen_eos = getattr(gen_cfg, "eos_token_id", None)
        if isinstance(gen_eos, int):
            eos_ids.add(gen_eos)
        elif isinstance(gen_eos, (list, tuple, set)):
            eos_ids.update(gen_eos)
        if self.tokenizer.eos_token_id is not None:
            eos_ids.add(self.tokenizer.eos_token_id)
        return eos_ids or None

    def submit_request(
        self,
        prompt: str,
        max_new_tokens: int,
        stop_on_eos: bool = True,
        sampling_params: SamplingParams | None = None,
        use_chat_template: bool = False,
        system_prompt: str | None = None,
    ) -> Request:
        """接收用户文本请求：可选套用 Chat Template -> 分词 -> 封装 Request -> 放入调度器 waiting 队列"""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens 不能为负数: {max_new_tokens}")
        if use_chat_template:
            if not hasattr(self.tokenizer, "apply_chat_template"):
                raise ValueError("当前 tokenizer 不支持 apply_chat_template")
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = self.tokenizer.encode(
                formatted_prompt, add_special_tokens=False
            )
        else:
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        if not prompt_ids:
            raise ValueError("prompt 分词结果为空，无法执行推理")
        if len(prompt_ids) > self.max_seq_len:
            raise ValueError(
                f"prompt token 长度 ({len(prompt_ids)}) 超过 max_seq_len ({self.max_seq_len})"
            )
        req = Request(
            seq_id=self._next_seq_id,
            prompt=prompt,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=self._resolve_eos_token_ids() if stop_on_eos else None,
            sampling_params=sampling_params,
        )
        self._next_seq_id += 1
        self.all_requests[req.seq_id] = req
        self.scheduler.add_request(req)
        return req

    @torch.inference_mode()
    def _forward_batch(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        seq_meta: list[tuple[int, int, int, list[tuple[int, int]]]],
        sample_indices: list[int],
    ) -> torch.Tensor | None:
        """
        真正的混合 Batch 前向传播：
        所有共享权重层（Embedding / RMSNorm / QKV / RoPE / O_proj / SwiGLU）只做一次 [T, H] 批量计算！
        """
        # 1. 全 Batch 一次 Embedding -> [T, hidden_size]
        hidden = self.hf_model.model.embed_tokens(input_ids)
        total_tokens = hidden.shape[0]

        for layer_idx, layer in enumerate(self.hf_model.model.layers):
            residual = hidden
            normed = layer.input_layernorm(hidden)

            # 2. 全 Batch 一次大矩阵乘（GEMM）算出所有请求的 Q / K / V！
            q = layer.self_attn.q_proj(normed).view(
                total_tokens, self.num_heads, self.head_dim
            )  # [T, num_heads, head_dim]
            k = layer.self_attn.k_proj(normed).view(
                total_tokens, self.num_kv_heads, self.head_dim
            )  # [T, num_kv_heads, head_dim]
            v = layer.self_attn.v_proj(normed).view(
                total_tokens, self.num_kv_heads, self.head_dim
            )  # [T, num_kv_heads, head_dim]

            # 3. 全 Batch 一次向量化 RoPE（每条请求自带各自的 positions）
            q = apply_rope_varlen(q, self.rope_cos, self.rope_sin, positions)
            k = apply_rope_varlen(k, self.rope_cos, self.rope_sin, positions)

            # 4. 变长 Paged Attention（按 seq_meta 切片写入物理页并计算各序列注意力）
            attn_out_flat = torch.empty(
                (total_tokens, self.num_heads, self.head_dim),
                dtype=hidden.dtype,
                device=self.device,
            )

            for seq_id, offset, q_len, slots in seq_meta:
                q_i = q[offset : offset + q_len]  # [q_len, num_heads, head_dim]
                k_i = k[offset : offset + q_len]  # [q_len, num_kv_heads, head_dim]
                v_i = v[offset : offset + q_len]  # [q_len, num_kv_heads, head_dim]

                # write_tokens 期望 [num_kv_heads, q_len, head_dim]
                self.kv_cache.write_tokens(
                    layer_idx, slots, k_i.transpose(0, 1), v_i.transpose(0, 1)
                )
                # [num_kv_heads, kv_len, head_dim]
                k_all, v_all = self.kv_cache.read_sequence(layer_idx, seq_id)
                # [num_heads, kv_len, head_dim]
                k_all = repeat_kv_3d(k_all, self.num_kv_groups)
                v_all = repeat_kv_3d(v_all, self.num_kv_groups)

                q_i = q_i.transpose(0, 1)  # [num_heads, q_len, head_dim]
                kv_len = k_all.shape[1]

                # [num_heads, q_len, kv_len]
                scores = (q_i @ k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)
                if q_len > 1:
                    mask = torch.triu(
                        torch.ones(
                            q_len, kv_len, dtype=torch.bool, device=self.device
                        ),
                        diagonal=kv_len - q_len + 1,
                    )
                    scores.masked_fill_(mask, float("-inf"))

                # FP32 下做 Softmax 保证半精度数值稳定
                attn_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(
                    v_all.dtype
                )
                # [q_len, num_heads, head_dim]
                out_i = (attn_weights @ v_all).transpose(0, 1)
                attn_out_flat[offset : offset + q_len] = out_i

            # 5. 全 Batch 一次 O_proj + 残差 + SwiGLU MLP！
            hidden = residual + layer.self_attn.o_proj(
                attn_out_flat.reshape(total_tokens, -1)
            )
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        if not sample_indices:
            return None

        # 6. 只对需要采样的末尾 token 位置做 Norm + lm_head（省掉中间 Chunk 的词表投影！）
        sampled_hidden = self.hf_model.model.norm(
            hidden[sample_indices]
        )  # [num_sampled, hidden_size]
        return self.hf_model.lm_head(sampled_hidden)  # [num_sampled, vocab_size]

    def step(self) -> tuple[ChunkedSchedulerOutputs, list[Request], list[int]]:
        scheduled = self.scheduler.schedule()
        if not scheduled.scheduled_items:
            return scheduled, [], []

        input_ids, positions, seq_meta, sample_targets = self._prepare_ragged_batch(
            scheduled.scheduled_items
        )
        sample_indices = [idx for _, idx in sample_targets]

        logits = self._forward_batch(input_ids, positions, seq_meta, sample_indices)

        # 推进每条已调度请求的 num_computed_tokens 进度
        for item in scheduled.scheduled_items:
            item.req.num_computed_tokens += item.num_tokens

        # 只为算完 Prompt（或 Decode）的请求采样吐出新 token
        sampled_seq_ids: list[int] = []
        if logits is not None:
            for row_idx, (req, _) in enumerate(sample_targets):
                params = req.sampling_params or self.sampling_params
                next_tok = Sampler.sample(
                    logits[row_idx], req.all_token_ids, params=params
                )
                req.output_ids.append(next_tok)
                sampled_seq_ids.append(req.seq_id)

        finished = self.scheduler.finish_completed(
            [item.req for item in scheduled.scheduled_items]
        )
        return scheduled, finished, sampled_seq_ids

    def run_to_completion(self, verbose: bool = True) -> dict[int, str]:
        """持续步进直到所有提交的请求都生成完毕，返回 {seq_id: 生成文本}。"""
        step_idx = 0
        while self.scheduler.has_unfinished_requests():
            step_idx += 1
            scheduled, finished, sampled_seq_ids = self.step()

            if verbose:
                batch_desc = [
                    f"seq{item.req.seq_id}:{item.num_tokens}tok"
                    for item in scheduled.scheduled_items
                ]
                print(
                    f"[Step {step_idx:2d}] "
                    f"Batch({scheduled.total_batched_tokens}tok)={batch_desc} "
                    f"Sampled={sampled_seq_ids} "
                    f"Preempt={[r.seq_id for r in scheduled.preempted_reqs]} "
                    f"Done={[r.seq_id for r in finished]} "
                    f"FreeBlocks={self.kv_cache.manager.num_free_blocks}"
                )

        return {
            seq_id: self.tokenizer.decode(req.output_ids, skip_special_tokens=True)
            for seq_id, req in self.all_requests.items()
        }


# 向后兼容别名
MiniLLMEngine = BatchedMiniEngine


# ==============================================================================
# 端到端验收测试：Chunked Prefill 100% 数值对齐 + 混排 Batch 多请求演示
# ==============================================================================


def run_e2e_test(model_id: str | None = None) -> None:
    target_model = model_id or os.environ.get("MODEL_ID", MODEL_ID)
    print(f"正在加载模型权重: {target_model} ...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    try:
        hf_model = AutoModelForCausalLM.from_pretrained(
            target_model, dtype=torch.float32
        )
    except TypeError:
        # 兼容旧版 transformers（参数名为 torch_dtype）
        hf_model = AutoModelForCausalLM.from_pretrained(
            target_model, torch_dtype=torch.float32
        )
    hf_model.eval()
    print(f"模型加载完成，耗时 {time.perf_counter() - t0:.1f}s")

    # --------------------------------------------------------------------------
    # Test 1: Chunked Prefill 黄金基准对齐 —— 与 HuggingFace 官方 generate() 逐 Token 比对
    # --------------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("Test 1: 验证 Chunked Prefill (max_num_batched_tokens=3) 与官方 generate() 100% 一致")
    print("=" * 72)
    align_prompt = "The capital of France is"
    gen_len = 8

    inputs = tokenizer(align_prompt, return_tensors="pt")
    with torch.inference_mode():
        hf_out = hf_model.generate(
            **inputs,
            max_new_tokens=gen_len,
            do_sample=False,
            repetition_penalty=1.0,
            eos_token_id=None,
        )
    expected_new_ids = hf_out[0, inputs["input_ids"].shape[1] :].tolist()

    # 故意设置较小的 max_num_batched_tokens=3，强制触发多拍 Chunked Prefill
    engine_check = BatchedMiniEngine(
        hf_model,
        tokenizer,
        num_blocks=32,
        block_size=8,
        max_num_seqs=2,
        max_num_batched_tokens=3,
        max_seq_len=256,
    )
    req_check = engine_check.submit_request(
        align_prompt, max_new_tokens=gen_len, stop_on_eos=False
    )
    engine_check.run_to_completion(verbose=True)

    assert req_check.output_ids == expected_new_ids, (
        f"生成 Token 与官方不一致！\n  我们的输出: {req_check.output_ids}\n  官方参考  : {expected_new_ids}"
    )
    assert engine_check.kv_cache.manager.num_free_blocks == 32, (
        "请求结束后物理块未全部回收！"
    )
    print("[PASS] Test 1: Chunked Prefill + Ragged Batch 与官方 generate() 100% 逐 Token 对齐！")
    print(f"  Prompt : {align_prompt!r}")
    print(f"  Output : {tokenizer.decode(req_check.output_ids)!r}")

    # --------------------------------------------------------------------------
    # Test 2: 多请求混排 Decode + Chunked Prefill（Chat Template + EOS 自动早停）
    # --------------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("Test 2: 多请求混排（Chat Template + Chunked Prefill + EOS 早停 + Sampler）")
    print("=" * 72)
    engine = BatchedMiniEngine(
        hf_model,
        tokenizer,
        num_blocks=64,
        block_size=16,
        max_num_seqs=2,
        max_num_batched_tokens=16,
        max_seq_len=512,
        sampling_params=SamplingParams(
            temperature=0.5,
            top_k=5,
            top_p=0.7,
            repetition_penalty=1.1,
        ),
    )
    prompts = [
        ("1 + 1 等于几？只回答数字。", 32),
        ("用两句话简述 Python 列表和元组的区别。", 80),
        ("用一句话解释什么是 GPU。", 64),
    ]
    for p, max_tok in prompts:
        engine.submit_request(
            p,
            max_new_tokens=max_tok,
            stop_on_eos=True,
            use_chat_template=True,
        )

    t1 = time.perf_counter()
    results = engine.run_to_completion(verbose=True)
    elapsed = time.perf_counter() - t1

    print("\n--- 最终生成结果 ---")
    for seq_id, text in results.items():
        req = engine.all_requests[seq_id]
        print(f"[Req {seq_id}] Prompt: {req.prompt}")
        print(f"        Output: {text.strip()}\n")

    assert engine.kv_cache.manager.num_free_blocks == 64, "最终物理块未全部归还！"
    print(
        f"[PASS] Test 2: 3 条真实请求混排推理完成（总耗时 {elapsed:.2f}s，物理块 64/64 全部回收）"
    )
    print("=" * 72)


if __name__ == "__main__":
    run_e2e_test()
