"""
端到端 Batched Mini 推理引擎（Chunked Prefill + Ragged Batching + Prefix Caching + Sampler）。

核心特性：
1. ChunkedScheduler 按 token_budget 混排 Decode 与 Chunked Prefill，并自动命中共享前缀缓存
2. Ragged Batching 将多条变长请求的 token 打平为 [T, hidden_size]，共享一次大矩阵乘（GEMM）
3. 复用真实 HuggingFace 权重层 + 自研 PagedKVCache / PrefixCacheBlockManager + 变长 RoPE + Sampler
4. 端到端验证 Chunked Prefill / Prefix Caching 与 HuggingFace 官方 generate() 100% 逐 Token 对齐
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
import math
import os
import time
from typing import Protocol, Self, cast
from colab_sync.request import Request

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from colab_sync.kv_cache import (
    PagedKVCache,
    apply_rope_varlen,
    precompute_rope_freqs,
    repeat_kv_3d,
)
from colab_sync.sampler import Sampler, SamplingParams
from colab_sync.scheduler import (
    ChunkedScheduler,
    ChunkedSchedulerOutputs,
    ScheduledItem,
)

# 默认用 Qwen2.5-1.5B-Instruct，支持通过环境变量 MODEL_ID 指定其他模型名或本地路径（如 Google Drive 目录）
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")


class _TensorModuleProto(Protocol):
    """接收并返回一个 Tensor 的可调用神经网络子模块协议（Linear / RMSNorm / MLP 等）。"""

    def __call__(self, x: torch.Tensor, /) -> torch.Tensor: ...


class _SelfAttnProto(Protocol):
    """Decoder 层自注意力模块的 Q/K/V/O 投影权重协议。"""

    @property
    def q_proj(self) -> _TensorModuleProto: ...
    @property
    def k_proj(self) -> _TensorModuleProto: ...
    @property
    def v_proj(self) -> _TensorModuleProto: ...
    @property
    def o_proj(self) -> _TensorModuleProto: ...


class _DecoderLayerProto(Protocol):
    """单层 Decoder Block（Pre-Norm + GQA Attention + SwiGLU MLP）结构协议。"""

    @property
    def input_layernorm(self) -> _TensorModuleProto: ...
    @property
    def self_attn(self) -> _SelfAttnProto: ...
    @property
    def post_attention_layernorm(self) -> _TensorModuleProto: ...
    @property
    def mlp(self) -> _TensorModuleProto: ...


class _DecoderBackboneProto(Protocol):
    """Transformer 主干网络（Embedding + Layers + Final Norm）结构协议。"""

    @property
    def embed_tokens(self) -> _TensorModuleProto: ...
    @property
    def layers(self) -> Iterable[_DecoderLayerProto]: ...
    @property
    def norm(self) -> _TensorModuleProto: ...


class _CausalLMConfigProto(Protocol):
    """CausalLM 配置对象的核心架构超参数协议。"""

    @property
    def num_hidden_layers(self) -> int: ...
    @property
    def num_attention_heads(self) -> int: ...
    @property
    def num_key_value_heads(self) -> int: ...
    @property
    def hidden_size(self) -> int: ...


class _GenerationConfigProto(Protocol):
    """HuggingFace generation_config 的最小停止符协议。"""

    @property
    def eos_token_id(self) -> int | Sequence[int] | None: ...


class CausalLMModelProto(Protocol):
    """兼容 Qwen2 / Llama 等主流 Decoder-only CausalLM 模型的结构化接口协议。"""

    @property
    def config(self) -> _CausalLMConfigProto: ...
    @property
    def model(self) -> _DecoderBackboneProto: ...
    @property
    def lm_head(self) -> _TensorModuleProto: ...
    @property
    def generation_config(self) -> _GenerationConfigProto | None: ...

    def eval(self) -> Self: ...
    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...
    def generate(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int | None = None,
        do_sample: bool | None = None,
        repetition_penalty: float | None = None,
        eos_token_id: int | list[int] | None = None,
    ) -> torch.Tensor: ...


class TokenizerProto(Protocol):
    """分词器基础编解码接口协议。"""

    @property
    def eos_token_id(self) -> int | None: ...

    def encode(self, text: str, /, add_special_tokens: bool = True) -> list[int]: ...
    def decode(
        self, token_ids: Sequence[int], /, skip_special_tokens: bool = False
    ) -> str: ...


class _ChatTokenizerProto(TokenizerProto, Protocol):
    """支持 Chat Template 渲染的对话分词器接口协议。"""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str: ...


class _CallableTokenizerProto(TokenizerProto, Protocol):
    """支持直接调用返回 PyTorch 张量字典的分词器协议（用于 E2E 基准对比）。"""

    def __call__(
        self, text: str, *, return_tensors: str = "pt"
    ) -> Mapping[str, torch.Tensor]: ...


def _get_head_dim(config: _CausalLMConfigProto, num_heads: int) -> int:
    """读取单头维度：优先使用显式配置的 head_dim，否则按 hidden_size // num_heads 计算。"""
    raw_head_dim: object = getattr(config, "head_dim", None)
    if isinstance(raw_head_dim, int):
        return raw_head_dim
    return config.hidden_size // num_heads


def _get_rope_theta(config: _CausalLMConfigProto) -> float:
    """兼容 transformers 4.x/5.x 配置，提取 RoPE 基频 rope_theta（默认 10000.0）。"""
    raw_rope_params: object = getattr(config, "rope_parameters", None)
    if isinstance(raw_rope_params, Mapping):
        rope_params = cast(Mapping[str, object], raw_rope_params)
        theta_val = rope_params.get("rope_theta")
        if isinstance(theta_val, (int, float)):
            return float(theta_val)
    raw_theta: object = getattr(config, "rope_theta", None)
    if isinstance(raw_theta, (int, float)):
        return float(raw_theta)
    return 10000.0


class BatchedMiniEngine:
    """
    每拍只调用一次 _forward_batch()，把所有混排的 Decode + Chunked Prefill token
    打平为 [T, hidden_size]，所有 Linear / RMSNorm / RoPE / SwiGLU 共享一次大矩阵乘！
    """

    def __init__(
        self,
        hf_model: CausalLMModelProto,
        tokenizer: TokenizerProto,
        num_blocks: int = 64,
        block_size: int = 16,
        max_num_seqs: int = 4,
        max_num_batched_tokens: int = 256,
        max_seq_len: int = 512,
        sampling_params: SamplingParams | None = None,
    ):
        self.hf_model: CausalLMModelProto = hf_model.eval()
        self.tokenizer: TokenizerProto = tokenizer
        self.config: _CausalLMConfigProto = hf_model.config
        first_param = next(hf_model.parameters())
        self.device: torch.device = first_param.device
        self.dtype: torch.dtype = first_param.dtype
        self.max_seq_len: int = max_seq_len
        self.max_num_batched_tokens: int = max_num_batched_tokens

        self.num_layers: int = self.config.num_hidden_layers
        self.num_heads: int = self.config.num_attention_heads
        self.num_kv_heads: int = self.config.num_key_value_heads
        self.num_kv_groups: int = self.num_heads // self.num_kv_heads
        self.head_dim: int = _get_head_dim(self.config, self.num_heads)

        rope_theta = _get_rope_theta(self.config)
        cos, sin = precompute_rope_freqs(self.head_dim, max_seq_len, theta=rope_theta)
        self.rope_cos: torch.Tensor = cos.to(device=self.device, dtype=self.dtype)
        self.rope_sin: torch.Tensor = sin.to(device=self.device, dtype=self.dtype)

        self.kv_cache: PagedKVCache = PagedKVCache(
            num_layers=self.num_layers,
            num_blocks=num_blocks,
            block_size=block_size,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=str(self.device),
        )
        self.scheduler: ChunkedScheduler = ChunkedScheduler(
            block_manager=self.kv_cache.manager,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
        )
        self._next_seq_id: int = 1
        self.all_requests: dict[int, Request] = {}

        # 默认贪心解码，保证与官方 generate(do_sample=False) 对齐；支持引擎级与请求级覆盖
        self.sampling_params: SamplingParams = (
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
        """合并模型 generation_config 与 tokenizer 中的全部 EOS token ID（兼容多停止符模型）。"""
        eos_ids: set[int] = set()
        gen_cfg = self.hf_model.generation_config
        gen_eos = gen_cfg.eos_token_id if gen_cfg is not None else None
        if isinstance(gen_eos, int):
            eos_ids.add(gen_eos)
        elif gen_eos is not None:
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
            chat_tokenizer = cast(_ChatTokenizerProto, self.tokenizer)
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            formatted_prompt = chat_tokenizer.apply_chat_template(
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
                    _ = scores.masked_fill_(mask, float("-inf"))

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
        """
        引擎单拍执行闭环：
            1. 调度器按 token_budget 与 Prefix Cache 产出本拍混合 Batch；
            2. 打包扁平变长输入并执行一次批量前向计算；
            3. 推进 num_computed_tokens，并将真实写入 KV 池的新满块注册进前缀缓存；
            4. 仅对算完当前序列末尾的请求执行采样，最后回收已完成请求的物理块。
        """
        scheduled = self.scheduler.schedule()
        if not scheduled.scheduled_items:
            return scheduled, [], []

        input_ids, positions, seq_meta, sample_targets = self._prepare_ragged_batch(
            scheduled.scheduled_items
        )
        sample_indices = [idx for _, idx in sample_targets]

        logits = self._forward_batch(input_ids, positions, seq_meta, sample_indices)

        # 推进每条已调度请求的进度，并在真实 KV 落盘后注册新填满的完整块供后续请求共享
        for item in scheduled.scheduled_items:
            item.req.num_computed_tokens += item.num_tokens
            self.kv_cache.manager.register_full_blocks(
                item.req.seq_id,
                computed_token_ids=item.req.all_token_ids[: item.req.num_computed_tokens],
            )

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
                step_log = " ".join(
                    [
                        f"[Step {step_idx:2d}]",
                        f"Batch({scheduled.total_batched_tokens}tok)={batch_desc}",
                        f"Sampled={sampled_seq_ids}",
                        f"Preempt={[r.seq_id for r in scheduled.preempted_reqs]}",
                        f"Done={[r.seq_id for r in finished]}",
                        f"FreeBlocks={self.kv_cache.manager.num_free_blocks}",
                    ]
                )
                print(step_log)

        return {
            seq_id: self.tokenizer.decode(req.output_ids, skip_special_tokens=True)
            for seq_id, req in self.all_requests.items()
        }


# 向后兼容别名
MiniLLMEngine = BatchedMiniEngine


# ==============================================================================
# 端到端验收测试：Chunked Prefill 100% 数值对齐 + 混排 Batch 多请求演示
# ==============================================================================


def _load_hf_model_and_tokenizer(
    target_model: str,
) -> tuple[CausalLMModelProto, _CallableTokenizerProto]:
    """加载 HuggingFace 模型权重与分词器（自动兼容新旧版本 dtype / torch_dtype 参数）。"""
    raw_tokenizer: object = AutoTokenizer.from_pretrained(target_model)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
    try:
        raw_model: object = AutoModelForCausalLM.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            target_model, dtype=torch.float32
        )
    except TypeError:
        # 兼容旧版 transformers（参数名为 torch_dtype）
        raw_model = AutoModelForCausalLM.from_pretrained(  # pyright: ignore[reportUnknownMemberType]
            target_model, torch_dtype=torch.float32
        )
    hf_model = cast(CausalLMModelProto, cast(object, raw_model)).eval()
    tokenizer = cast(_CallableTokenizerProto, cast(object, raw_tokenizer))
    return hf_model, tokenizer


def run_e2e_test(model_id: str | None = None) -> None:
    target_model = model_id or os.environ.get("MODEL_ID", MODEL_ID)
    print(f"正在加载模型权重: {target_model} ...")
    t0 = time.perf_counter()
    hf_model, tokenizer = _load_hf_model_and_tokenizer(target_model)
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
    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask")
    with torch.inference_mode():
        hf_out = hf_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=gen_len,
            do_sample=False,
            repetition_penalty=1.0,
            eos_token_id=None,
        )
    expected_new_ids = [
        int(tok.item()) for tok in hf_out[0, input_ids.shape[1] :]
    ]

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
    _ = engine_check.run_to_completion(verbose=True)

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
        _ = engine.submit_request(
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

    # --------------------------------------------------------------------------
    # Test 3: Automatic Prefix Caching（共享长 System Prompt 加速 + 数值 100% 一致）
    # --------------------------------------------------------------------------
    print("\n" + "=" * 72)
    print("Test 3: Prefix Caching 共享长 System Prompt 命中加速与数值一致性验证")
    print("=" * 72)
    long_system_prompt = (
        "你是一位资深分布式系统与大模型推理引擎架构师。"
        "请始终遵循以下回答规范："
        "1. 回答准确、简明、直击核心原理；"
        "2. 避免空泛措辞，尽量结合内存管理、调度队列或算子特征解释；"
        "3. 每条回答控制在一到两句话以内；"
        "4. 不要输出与问题无关的寒暄或免责声明。"
    )
    user_q1 = "PagedAttention 和 Paged KV Cache 的核心区别是什么？"
    user_q2 = "Chunked Prefill 主要解决了什么延迟问题？"
    apc_gen_len = 24

    # 3A. 冷启动基线：在全新引擎中直接跑 user_q2（无前缀缓存）
    engine_cold = BatchedMiniEngine(
        hf_model,
        tokenizer,
        num_blocks=64,
        block_size=16,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        max_seq_len=512,
    )
    req_q2_cold = engine_cold.submit_request(
        user_q2,
        max_new_tokens=apc_gen_len,
        stop_on_eos=True,
        use_chat_template=True,
        system_prompt=long_system_prompt,
    )
    t_cold = time.perf_counter()
    cold_tokens = 0
    while engine_cold.scheduler.has_unfinished_requests():
        sched_c, _, _ = engine_cold.step()
        cold_tokens += sched_c.total_batched_tokens
    cold_elapsed = time.perf_counter() - t_cold

    # 3B. 热缓存引擎：先跑 user_q1 预热共享 System Prompt，再跑 user_q2 命中前缀缓存
    engine_apc = BatchedMiniEngine(
        hf_model,
        tokenizer,
        num_blocks=64,
        block_size=16,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        max_seq_len=512,
    )
    _ = engine_apc.submit_request(
        user_q1,
        max_new_tokens=apc_gen_len,
        stop_on_eos=True,
        use_chat_template=True,
        system_prompt=long_system_prompt,
    )
    _ = engine_apc.run_to_completion(verbose=False)

    req_q2_warm = engine_apc.submit_request(
        user_q2,
        max_new_tokens=apc_gen_len,
        stop_on_eos=True,
        use_chat_template=True,
        system_prompt=long_system_prompt,
    )
    t_warm = time.perf_counter()
    warm_tokens = 0
    while engine_apc.scheduler.has_unfinished_requests():
        sched_w, _, _ = engine_apc.step()
        warm_tokens += sched_w.total_batched_tokens
    warm_elapsed = time.perf_counter() - t_warm

    skipped_tokens = cold_tokens - warm_tokens
    assert req_q2_warm.output_ids == req_q2_cold.output_ids, (
        "Prefix Caching 命中后生成的 Token 与冷启动基线不一致！"
    )
    assert skipped_tokens > 0, "未命中任何前缀缓存块！"
    assert engine_apc.kv_cache.manager.num_free_blocks == 64, "APC 物理块未全部回收！"
    print(
        f"[PASS] Test 3: Prefix Caching 跳过 {skipped_tokens} 个共享前缀 token"
        + f"（前向总 token: {cold_tokens} -> {warm_tokens}，"
        + f"耗时: {cold_elapsed:.2f}s -> {warm_elapsed:.2f}s），输出 100% 逐 Token 一致！"
    )
    print(f"  Prompt : {user_q2}")
    print(f"  Output : {tokenizer.decode(req_q2_warm.output_ids, skip_special_tokens=True).strip()}")
    print("=" * 72)


if __name__ == "__main__":
    run_e2e_test()
