"""
阶段 1.9 实战：端到端 Mini 推理引擎串联（真实开源模型 + 分页 KV Cache + Continuous Batching）

学习目标：
1. 把前面三关写完的组件（GQA+RoPE、PagedKVCache、ContinuousBatchingScheduler）全部串起来
2. 加载真实开源权重（默认 Qwen2.5-0.5B-Instruct，可一行切换 TinyLlama-1.1B / Qwen2.5-1.5B），
   完全绕开 HuggingFace 的 generate() 和 DynamicCache 黑盒
3. 接收多条真实文本请求，跑通 接收请求 -> 分词 -> Continuous Batching 调度 ->
   Prefill/Decode 写入物理页 -> 吐出可读文本 的完整推理闭环，并与官方 generate() 100% 对齐！

Colab CPU 使用方式：
1. 确保已安装 transformers（Colab 默认自带，若无执行 `!pip install -q transformers`）
2. 补全标注了 `TODO 1`、`TODO 2`、`TODO 3` 的代码
3. 运行脚本，看到端到端真实中文回复 + 与官方 generate() 100% Token 对齐 PASS 即通关！
"""

import math
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# 默认用 Qwen2.5-0.5B-Instruct（下载 ~1GB，Colab CPU FP32 占 ~2GB 内存，中英文都流畅）
# 想试 1B+ 模型可直接改成 "TinyLlama/TinyLlama-1.1B-Chat-v1.0" 或 "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


# ==============================================================================
# 1. 前三关已通关的核心组件（RoPE / GQA / BlockManager / PagedKVCache / Scheduler）
# ==============================================================================


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int
) -> torch.Tensor:
    seq_len = x.shape[2]
    cos_slice = cos[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
    sin_slice = sin[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
    return (x * cos_slice) + (rotate_half(x) * sin_slice)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    bsz, n_kv, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv * n_rep, seq_len, head_dim)
    )


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: deque[int] = deque(range(num_blocks))
        self.block_tables: dict[int, list[int]] = {}
        self.seq_lens: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def can_allocate(self, seq_id: int, num_tokens: int) -> bool:
        old_len = self.seq_lens.get(seq_id, 0)
        existing_blocks = len(self.block_tables.get(seq_id, []))
        needed_blocks = math.ceil((old_len + num_tokens) / self.block_size)
        return (needed_blocks - existing_blocks) <= len(self.free_blocks)

    def allocate_slots(self, seq_id: int, num_tokens: int) -> list[tuple[int, int]]:
        old_len = self.seq_lens.get(seq_id, 0)
        existing_blocks = len(self.block_tables.get(seq_id, []))
        new_len = old_len + num_tokens
        needed_blocks = math.ceil(new_len / self.block_size)
        extra_blocks = needed_blocks - existing_blocks
        if extra_blocks > len(self.free_blocks):
            raise RuntimeError("OOM: 无可用物理块")

        table = self.block_tables.setdefault(seq_id, [])
        for _ in range(extra_blocks):
            table.append(self.free_blocks.popleft())

        slots = [
            (table[pos // self.block_size], pos % self.block_size)
            for pos in range(old_len, new_len)
        ]
        self.seq_lens[seq_id] = new_len
        return slots

    def free_sequence(self, seq_id: int) -> None:
        if seq_id not in self.block_tables:
            return
        self.free_blocks.extend(self.block_tables.pop(seq_id))
        del self.seq_lens[seq_id]


class PagedKVCache:
    """物理 KV Cache 池：[num_layers, num_blocks, num_kv_heads, block_size, head_dim]"""

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ):
        self.manager = BlockManager(num_blocks=num_blocks, block_size=block_size)
        pool_shape = (num_layers, num_blocks, num_kv_heads, block_size, head_dim)
        self.k_pool = torch.zeros(pool_shape, dtype=dtype, device=device)
        self.v_pool = torch.zeros(pool_shape, dtype=dtype, device=device)

    def write_tokens(
        self,
        layer_idx: int,
        slots: list[tuple[int, int]],
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> None:
        for i, (phys_block_id, offset) in enumerate(slots):
            self.k_pool[layer_idx, phys_block_id, :, offset, :] = k_new[:, i, :]
            self.v_pool[layer_idx, phys_block_id, :, offset, :] = v_new[:, i, :]

    def read_sequence(
        self, layer_idx: int, seq_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        block_table = self.manager.block_tables[seq_id]
        seq_len = self.manager.seq_lens[seq_id]
        k_blocks = self.k_pool[layer_idx, block_table]
        k_seq = k_blocks.transpose(0, 1).reshape(
            k_blocks.shape[1], -1, k_blocks.shape[-1]
        )[:, :seq_len, :]
        v_blocks = self.v_pool[layer_idx, block_table]
        v_seq = v_blocks.transpose(0, 1).reshape(
            v_blocks.shape[1], -1, v_blocks.shape[-1]
        )[:, :seq_len, :]
        return k_seq, v_seq


class SeqStatus(Enum):
    WAITING = "WAITING"
    RUNNING = "RUNNING"
    FINISHED = "FINISHED"


@dataclass
class Request:
    seq_id: int
    prompt: str
    prompt_ids: list[int]
    max_new_tokens: int
    eos_token_id: int | None = None
    output_ids: list[int] = field(default_factory=list)
    status: SeqStatus = SeqStatus.WAITING

    @property
    def all_token_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def is_finished(self) -> bool:
        if len(self.output_ids) >= self.max_new_tokens:
            return True
        if (
            self.eos_token_id is not None
            and self.output_ids
            and self.output_ids[-1] == self.eos_token_id
        ):
            return True
        return False


@dataclass
class SchedulerOutputs:
    prefill_reqs: list[Request] = field(default_factory=list)
    decode_reqs: list[Request] = field(default_factory=list)
    preempted_reqs: list[Request] = field(default_factory=list)
    # 新增：记录本拍给每条 seq_id 新分配的物理槽位 [(phys_block_id, offset), ...]
    allocated_slots: dict[int, list[tuple[int, int]]] = field(default_factory=dict)


class ContinuousBatchingScheduler:
    """阶段 1.8 调度器（正序 FCFS + 记录每条请求本拍拿到的物理槽位）"""

    def __init__(self, block_manager: BlockManager, max_num_seqs: int):
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []

    def add_request(self, req: Request) -> None:
        req.status = SeqStatus.WAITING
        self.waiting.append(req)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt_last_running(self) -> Request:
        victim = self.running.pop()
        self.block_manager.free_sequence(victim.seq_id)
        victim.status = SeqStatus.WAITING
        self.waiting.appendleft(victim)
        return victim

    def schedule(self) -> SchedulerOutputs:
        outputs = SchedulerOutputs()
        i = 0
        while i < len(self.running):
            req = self.running[i]
            while not self.block_manager.can_allocate(req.seq_id, 1):
                if len(self.running) > 1:
                    victim = self._preempt_last_running()
                    outputs.preempted_reqs.append(victim)
                    if victim is req:
                        break
                else:
                    raise RuntimeError(f"单条请求 {req.seq_id} 超出总 KV Cache 容量")
            if i < len(self.running) and self.running[i] is req:
                slots = self.block_manager.allocate_slots(req.seq_id, 1)
                outputs.allocated_slots[req.seq_id] = slots
                outputs.decode_reqs.append(req)
                i += 1

        if not outputs.preempted_reqs:
            while self.waiting and len(self.running) < self.max_num_seqs:
                req = self.waiting[0]
                if not self.block_manager.can_allocate(req.seq_id, req.total_len):
                    break
                self.waiting.popleft()
                slots = self.block_manager.allocate_slots(req.seq_id, req.total_len)
                outputs.allocated_slots[req.seq_id] = slots
                req.status = SeqStatus.RUNNING
                self.running.append(req)
                outputs.prefill_reqs.append(req)
        return outputs

    def finish_completed(self, reqs: list[Request]) -> list[Request]:
        finished: list[Request] = []
        for req in reqs:
            if req.is_finished:
                req.status = SeqStatus.FINISHED
                self.block_manager.free_sequence(req.seq_id)
                self.running.remove(req)
                finished.append(req)
        return finished


# ==============================================================================
# 2. 端到端 Mini 推理引擎：接管真实权重 + Paged KV + 调度器（TODO 1 / 2 / 3）
# ==============================================================================


class MiniLLMEngine:
    """
    端到端极简推理引擎：
    - 复用真实 HuggingFace 模型的权重层（Embedding / RMSNorm / Linear / SwiGLU / lm_head）
    - 用我们自己的 PagedKVCache 和 GQA+RoPE Attention 接管全部注意力与缓存逻辑
    - 用 ContinuousBatchingScheduler 驱动多请求并发 Prefill / Decode
    """

    def __init__(
        self,
        hf_model,
        tokenizer,
        num_blocks: int = 64,
        block_size: int = 16,
        max_num_seqs: int = 2,
        max_seq_len: int = 512,
    ):
        self.hf_model = hf_model.eval()
        self.tokenizer = tokenizer
        self.config = hf_model.config
        self.device = next(hf_model.parameters()).device
        self.dtype = next(hf_model.parameters()).dtype

        self.num_layers = self.config.num_hidden_layers
        self.num_heads = self.config.num_attention_heads
        self.num_kv_heads = self.config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = self.config.hidden_size // self.num_heads

        rope_params = getattr(self.config, "rope_parameters", None) or {}
        rope_theta = rope_params.get("rope_theta", getattr(self.config, "rope_theta", 10000.0))
        print(f"[Debug] 使用的 rope_theta = {rope_theta}")

        # rope_theta = getattr(self.config, "rope_theta", 10000.0)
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
        self.scheduler = ContinuousBatchingScheduler(
            block_manager=self.kv_cache.manager,
            max_num_seqs=max_num_seqs,
        )
        self._next_seq_id = 1
        self.all_requests: dict[int, Request] = {}

    def submit_request(
        self, prompt: str, max_new_tokens: int, stop_on_eos: bool = True
    ) -> Request:
        """接收用户文本请求：分词 -> 封装 Request -> 放入调度器 waiting 队列"""
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        req = Request(
            seq_id=self._next_seq_id,
            prompt=prompt,
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.tokenizer.eos_token_id if stop_on_eos else None,
        )
        self._next_seq_id += 1
        self.all_requests[req.seq_id] = req
        self.scheduler.add_request(req)
        return req

    @torch.inference_mode()
    def _forward_single_seq(
        self,
        seq_id: int,
        token_ids: list[int],
        start_pos: int,
        slots: list[tuple[int, int]],
    ) -> torch.Tensor:
        """
        使用真实模型权重 + 我们的 PagedKVCache，对单条序列执行一次前向计算。

        参数:
            seq_id: 请求 ID
            token_ids: 本次送入模型的 token 列表（Prefill 为完整序列，Decode 为长度 1 的列表）
            start_pos: 起始位置（Prefill 为 0，Decode 为当前历史长度）
            slots: 本次新 token 对应的物理槽位列表 [(phys_block_id, offset), ...]

        返回:
            last_logits: 最后一个位置的词表 logits，形状为 [vocab_size]
        """
        input_ids = torch.tensor(
            [token_ids], dtype=torch.long, device=self.device
        )  # [1, q_len]
        q_len = input_ids.shape[1]
        hidden = self.hf_model.model.embed_tokens(input_ids)  # [1, q_len, hidden_size]

        for layer_idx, layer in enumerate(self.hf_model.model.layers):
            residual = hidden
            normed = layer.input_layernorm(hidden)

            # 1. 复用真实权重投影 Q / K / V（自动兼容 Qwen2 的 bias=True 与 Llama 的 bias=False）
            # [1, num_heads, q_len, head_dim]
            q = (
                layer.self_attn.q_proj(normed)
                .view(1, q_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                layer.self_attn.k_proj(normed)
                .view(1, q_len, self.num_kv_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                layer.self_attn.v_proj(normed)
                .view(1, q_len, self.num_kv_heads, self.head_dim)
                .transpose(1, 2)
            )

            # 2. 对 Q、K 施加 RoPE
            q = apply_rope(q, self.rope_cos, self.rope_sin, start_pos=start_pos)
            k = apply_rope(k, self.rope_cos, self.rope_sin, start_pos=start_pos)

            # ==================================================================
            # TODO 1: 把当前步的 k, v 写入 PagedKVCache，再按页表读出完整历史做 GQA 注意力
            # 步骤提示:
            #   1. 写入物理池（注意 write_tokens 期望的形状是 [num_kv_heads, q_len, head_dim]，
            #      需要把 batch 维 0 squeeze 掉，即 k[0], v[0]）：
            #        self.kv_cache.write_tokens(layer_idx, slots, k[0], v[0])
            #   2. 按页表读出该序列截至当前步的完整 k_all, v_all：
            #        k_all, v_all = self.kv_cache.read_sequence(layer_idx, seq_id)
            #      再 unsqueeze(0) 恢复 batch 维 -> [1, num_kv_heads, kv_len, head_dim]
            #   3. repeat_kv 扩展 KV 头 -> 计算缩放点积 scores -> 若 q_len > 1 加 Causal Mask
            #      -> F.softmax(scores, dim=-1) @ v_all 得到 attn_out（形状 [1, num_heads, q_len, head_dim]）
            # ==================================================================
            self.kv_cache.write_tokens(layer_idx, slots, k[0], v[0])

            # num_kv_heads, kv_len, head_dim]
            k_all, v_all = self.kv_cache.read_sequence(layer_idx, seq_id)

            # [1, num_kv_heads, kv_len, head_dim]
            k_all = k_all.unsqueeze(0)
            v_all = v_all.unsqueeze(0)

            # [1, num_heads, kv_len, head_dim]
            k_all = repeat_kv(k_all, self.num_kv_groups)
            v_all = repeat_kv(v_all, self.num_kv_groups)

            # [1, num_heads, q_len, kv_len]
            scores = (q @ k_all.transpose(-1, -2)) / math.sqrt(self.head_dim)
            if q_len > 1:
                mask = torch.triu(
                    torch.ones(
                        q_len, k_all.shape[2], device=self.device, dtype=torch.bool
                    ),
                    diagonal=k_all.shape[2] - q_len + 1,
                )
                scores.masked_fill_(mask, float("-inf"))

            # [1, num_heads, q_len, head_dim]
            attn_out = F.softmax(scores, dim=-1) @ v_all

            # [1, q_len, num_heads * head_dim] = [1, q_len, hidden_size]
            attn_out = attn_out.transpose(1, 2).contiguous().view(1, q_len, -1)
            hidden = residual + layer.self_attn.o_proj(attn_out)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        hidden = self.hf_model.model.norm(hidden)
        # 优化：只对最后一个 token 做 lm_head 投影，避免 Prefill 时计算无用位置的词表大矩阵乘！
        last_logits = self.hf_model.lm_head(hidden[:, -1, :]).squeeze(0)  # [vocab_size]
        return last_logits

    def step(self) -> tuple[SchedulerOutputs, list[Request]]:
        """
        引擎单步迭代：调度 -> 执行 Prefill & Decode -> Greedy 采样吐出新 token -> 回收完成请求。
        """
        # ======================================================================
        # TODO 2: 串联调度器与模型前向，完成一拍迭代
        # 步骤提示:
        #   1. 调用 scheduled = self.scheduler.schedule()
        #   2. 处理 Prefill 请求（for req in scheduled.prefill_reqs）：
        #      - 送入完整已有序列 req.all_token_ids，start_pos = 0
        #      - 槽位为 scheduled.allocated_slots[req.seq_id]
        #      - 调用 self._forward_single_seq(...) 拿到 last_logits
        #      - 贪心采样：next_tok = int(torch.argmax(last_logits).item())
        #      - req.output_ids.append(next_tok)
        #   3. 处理 Decode 请求（for req in scheduled.decode_reqs）：
        #      - 只送入最后一个 token：[req.all_token_ids[-1]]
        #      - start_pos = req.total_len - 1
        #      - 槽位为 scheduled.allocated_slots[req.seq_id]
        #      - 调用 self._forward_single_seq(...) 拿到 last_logits -> 贪心采样 -> append 到 req.output_ids
        #   4. 调用 finished = self.scheduler.finish_completed(scheduled.prefill_reqs + scheduled.decode_reqs)
        #   5. 返回 (scheduled, finished)
        # ======================================================================

        scheduled = self.scheduler.schedule()

        for req in scheduled.prefill_reqs:
            slots = scheduled.allocated_slots[req.seq_id]
            last_logits = self._forward_single_seq(req.seq_id, req.all_token_ids, start_pos=0, slots=slots)
            next_tok = int(torch.argmax(last_logits).item())
            req.output_ids.append(next_tok)

        for req in scheduled.decode_reqs:
            slots = scheduled.allocated_slots[req.seq_id]
            start_pos = req.total_len - 1
            last_logits = self._forward_single_seq(req.seq_id, [req.all_token_ids[-1]], start_pos=start_pos, slots=slots)
            next_tok = int(torch.argmax(last_logits).item())
            req.output_ids.append(next_tok)

        finished = self.scheduler.finish_completed(scheduled.prefill_reqs + scheduled.decode_reqs)

        return (scheduled, finished)

    def run_to_completion(self, verbose: bool = True) -> dict[int, str]:
        """
        持续步进直到所有提交的请求都生成完毕，返回 {seq_id: 生成文本}。
        """
        # ======================================================================
        # TODO 3: 编写引擎主循环并解码最终输出文本
        # 步骤提示:
        #   1. 初始化 step_idx = 0
        #   2. while self.scheduler.has_unfinished_requests():
        #        step_idx += 1
        #        scheduled, finished = self.step()
        #        （如果 verbose 为 True，可打印每一步的 Prefill / Decode / Done / FreeBlocks 状态）
        #   3. 循环结束后，对 self.all_requests 里的每条请求用
        #      self.tokenizer.decode(req.output_ids, skip_special_tokens=True) 解码生成文本，
        #      组成 {seq_id: text} 字典并返回
        # ======================================================================

        step_idx = 0
        while self.scheduler.has_unfinished_requests():
            step_idx += 1
            scheduled, finished = self.step()

            if verbose:
                print(
                    f"[Step {step_idx:2d}] Prefill={[r.seq_id for r in scheduled.prefill_reqs]} "
                    f"Decode={[r.seq_id for r in scheduled.decode_reqs]} "
                    f"Done={[r.seq_id for r in finished]} "
                    f"FreeBlocks={self.kv_cache.manager.num_free_blocks}"
                )

        return {
            seq_id: self.tokenizer.decode(req.output_ids, skip_special_tokens=True)
            for seq_id, req in self.all_requests.items()
        }



# ==============================================================================
# 3. 端到端验收测试：与 HuggingFace 官方 generate() 100% 数值对齐 + 多请求并发演示
# ==============================================================================


def run_e2e_test() -> None:
    print(f"正在加载真实模型权重: {MODEL_ID}（CPU FP32，首次运行需下载约 1GB）...")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    hf_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
    hf_model.eval()
    print(f"模型加载完成，耗时 {time.perf_counter() - t0:.1f}s")

    # --------------------------------------------------------------------------
    # Test 1: 黄金基准对齐 —— 与 HuggingFace 官方 model.generate() 逐 Token 比对
    # --------------------------------------------------------------------------
    print("\n" + "=" * 68)
    print("Test 1: 验证 MiniLLMEngine 输出与 HuggingFace 官方 generate() 100% 一致")
    print("=" * 68)
    align_prompt = "The capital of France is"
    gen_len = 8

    # 官方参考输出
    inputs = tokenizer(align_prompt, return_tensors="pt")
    with torch.inference_mode():
        print("[Debug] HF 默认 repetition_penalty =", hf_model.generation_config.repetition_penalty)
        hf_out = hf_model.generate(
            **inputs,
            max_new_tokens=gen_len,
            do_sample=False,
            repetition_penalty=1.0,
            eos_token_id=None,
        )

    expected_new_ids = hf_out[0, inputs["input_ids"].shape[1] :].tolist()

    # 我们的 MiniLLMEngine 输出
    engine_check = MiniLLMEngine(
        hf_model, tokenizer, num_blocks=32, block_size=8, max_num_seqs=2
    )
    req_check = engine_check.submit_request(
        align_prompt, max_new_tokens=gen_len, stop_on_eos=False
    )
    engine_check.run_to_completion(verbose=False)

    assert req_check.output_ids == expected_new_ids, (
        f"生成 Token 与官方不一致！\n  我们的输出: {req_check.output_ids}\n  官方参考  : {expected_new_ids}"
    )
    assert engine_check.kv_cache.manager.num_free_blocks == 32, (
        "请求结束后物理块未全部回收！"
    )
    print("[PASS] Test 1: 与 HuggingFace 官方 generate() 100% 逐 Token 对齐！")
    print(f"  Prompt : {align_prompt!r}")
    print(f"  Output : {tokenizer.decode(req_check.output_ids)!r}")

    # --------------------------------------------------------------------------
    # Test 2: 多请求 Continuous Batching 端到端实战（max_num_seqs=2，提交 3 条真实请求）
    # --------------------------------------------------------------------------
    print("\n" + "=" * 68)
    print(
        "Test 2: 多请求 Continuous Batching 端到端推理演示（观察短请求早退 + 新请求插队）"
    )
    print("=" * 68)
    engine = MiniLLMEngine(
        hf_model, tokenizer, num_blocks=48, block_size=8, max_num_seqs=2
    )
    prompts = [
        ("用一句话解释什么是 GPU：", 12),  # 请求 1（短输出，先结束释放槽位）
        ("Python 列表和元组的区别是：", 20),  # 请求 2（长输出）
        ("1 + 1 等于几？答：", 10),  # 请求 3（初始排队，请求 1 结束后无缝插队！）
    ]
    for p, max_tok in prompts:
        engine.submit_request(p, max_new_tokens=max_tok, stop_on_eos=True)

    t1 = time.perf_counter()
    results = engine.run_to_completion(verbose=True)
    elapsed = time.perf_counter() - t1

    print("\n--- 最终生成结果 ---")
    for seq_id, text in results.items():
        req = engine.all_requests[seq_id]
        print(f"[Req {seq_id}] Prompt: {req.prompt}")
        print(f"        Output: {text.strip()}\n")

    assert engine.kv_cache.manager.num_free_blocks == 48, "最终物理块未全部归还！"
    print(
        f"[PASS] Test 2: 3 条真实请求端到端推理完成（总耗时 {elapsed:.2f}s，物理块 48/48 全部回收）"
    )
    print("=" * 68)
    print("恭喜！你已经从零搭出了一套能跑真实开源大模型的迷你推理引擎。")


if __name__ == "__main__":
    run_e2e_test()
