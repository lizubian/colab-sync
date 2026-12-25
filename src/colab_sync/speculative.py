"""
阶段 1.13 实战：从零手写 Speculative Decoding（投机采样 + 拒绝采样 + KV Cache 回滚）

学习目标：
1. 实现支持回滚（Rollback）的 KV Cache，处理“草稿被拒后多余 KV 槽位退回”
2. 亲手实现 Leviathan et al. 的 Rejection Sampling（拒绝采样）无损验收算法，
   并用 20,000 次蒙特卡洛抽样亲眼验证：哪怕草稿分布 q 和目标分布 p 截然不同，
   最终吐出的分布依然 100% 收敛到目标分布 p！
3. 跑通完整 Draft 起草 -> Target 一次前向并行验证 K+1 位 -> 验收与双缓存对齐回滚 的主循环，
   并与纯 Target 贪心生成做到 100% 逐 Token 一致。

使用方式（Colab CPU）：
1. 补全标注了 `TODO 1`、`TODO 2`、`TODO 3` 的代码
2. 运行脚本，看到 4 项验收单测全部 PASS 即通关（无需下载外部权重，CPU 上 2 秒跑完）！
"""

from torch._tensor import Tensor

from torch._tensor import Tensor

from torch.nn.parameter import Parameter


import math
from dataclasses import dataclass
from torch.nn.modules.container import ModuleList
from torch.nn.modules.sparse import Embedding
from torch.nn.modules.linear import Linear

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. 轻量模型与支持 Rollback 的 KV Cache（TODO 1）
# ==============================================================================


@dataclass
class MiniConfig:
    vocab_size: int = 64
    hidden_size: int = 64
    intermediate_size: int = 128
    num_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 2
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps: float = eps
        self.weight: Parameter = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def precompute_rope(head_dim: int, max_seq_len: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(max_seq_len).float(), inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int) -> torch.Tensor:
    q_len = x.shape[2]
    c = cos[start_pos : start_pos + q_len].unsqueeze(0).unsqueeze(0)
    s = sin[start_pos : start_pos + q_len].unsqueeze(0).unsqueeze(0)
    x1, x2 = x.chunk(2, dim=-1)
    return (x * c) + (torch.cat([-x2, x1], dim=-1) * s)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, n_kv, s, d = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, s, d).reshape(b, n_kv * n_rep, s, d)


class RollbackKVCache:
    """
    支持截断回滚（Rollback）的静态 KV Cache：
    Speculative Decoding 中，Target 一次前向会写入 K+1 个 token 的 KV，
    若只接受了前 m 个草稿，必须把多余写入的槽位干净退回到 target_len！
    """

    def __init__(self, num_layers: int, num_kv_heads: int, max_seq_len: int, head_dim: int):
        self.num_layers: int = num_layers
        self.max_seq_len: int = max_seq_len
        self.seq_len: int = 0
        self.k_cache: list[Tensor] = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), dtype=torch.float32)
            for _ in range(num_layers)
        ]
        self.v_cache: list[Tensor] = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), dtype=torch.float32)
            for _ in range(num_layers)
        ]

    def update(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor, start_pos: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        new_len = k_new.shape[2]
        end_pos = start_pos + new_len
        if end_pos > self.max_seq_len:
            raise ValueError(f"超出 max_seq_len={self.max_seq_len}")
        self.k_cache[layer_idx][:, :, start_pos:end_pos, :] = k_new
        self.v_cache[layer_idx][:, :, start_pos:end_pos, :] = v_new
        if layer_idx == self.num_layers - 1:
            self.seq_len = end_pos
        return self.k_cache[layer_idx][:, :, :end_pos, :], self.v_cache[layer_idx][:, :, :end_pos, :]

    def rollback(self, target_len: int) -> None:
        """
        将缓存有效长度回滚到 target_len（后续写入会自动覆盖废弃槽位）。
        （思考：若换成 PagedKVCache，回滚除了改 seq_len，还要把多余尾部物理块 pop 归还给 BlockManager！）
        """
        # ======================================================================
        # TODO 1: 实现 KV Cache 回滚校验与长度截断
        # 提示:
        #   1. 校验 0 <= target_len <= self.seq_len，不合法则抛出 ValueError
        #   2. 将 self.seq_len 更新为 target_len
        # ======================================================================
        if not 0 <= target_len <= self.seq_len:
            raise ValueError(f"目标缓存长度错误, current_len: {self.seq_len}, target_len: {target_len}")
        
        self.seq_len = target_len

class MiniBlock(nn.Module):
    def __init__(self, cfg: MiniConfig, layer_idx: int):
        super().__init__()
        self.layer_idx: int = layer_idx
        self.n_h, self.n_kv, self.d = cfg.num_heads, cfg.num_kv_heads, cfg.head_dim
        self.n_rep: int = self.n_h // self.n_kv
        self.norm1: RMSNorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.q_proj: Linear = nn.Linear(cfg.hidden_size, self.n_h * self.d, bias=False)
        self.k_proj: Linear = nn.Linear(cfg.hidden_size, self.n_kv * self.d, bias=False)
        self.v_proj: Linear = nn.Linear(cfg.hidden_size, self.n_kv * self.d, bias=False)
        self.o_proj: Linear = nn.Linear(self.n_h * self.d, cfg.hidden_size, bias=False)
        self.norm2: RMSNorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.gate: Linear = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up: Linear = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down: Linear = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int, kv_cache: RollbackKVCache | None):
        b, q_len, _ = x.shape
        h = self.norm1(x)
        q = apply_rope(self.q_proj(h).view(b, q_len, self.n_h, self.d).transpose(1, 2), cos, sin, start_pos)
        k = apply_rope(self.k_proj(h).view(b, q_len, self.n_kv, self.d).transpose(1, 2), cos, sin, start_pos)
        v = self.v_proj(h).view(b, q_len, self.n_kv, self.d).transpose(1, 2)
        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v, start_pos=start_pos)
        k, v = repeat_kv(k, self.n_rep), repeat_kv(v, self.n_rep)
        kv_len = k.shape[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d)
        if q_len > 1:
            mask = torch.triu(torch.ones(q_len, kv_len, dtype=torch.bool), diagonal=kv_len - q_len + 1)
            scores.masked_fill_(mask, float("-inf"))
        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous().view(b, q_len, -1)
        x = x + self.o_proj(out)
        h2 = self.norm2(x)
        return x + self.down(F.silu(self.gate(h2)) * self.up(h2))


class MiniLLM(nn.Module):
    def __init__(self, cfg: MiniConfig):
        super().__init__()
        self.cfg: MiniConfig = cfg
        self.embed: Embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers: ModuleList = nn.ModuleList([MiniBlock(cfg, i) for i in range(cfg.num_layers)])
        self.norm: RMSNorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head: Linear = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.forward_calls: int = 0  # 统计前向调用次数，用来量化投机采样省了多少次大模型前向

    def forward(self, input_ids: torch.Tensor, start_pos: int = 0, kv_cache: RollbackKVCache | None = None):
        self.forward_calls += 1
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x, self.cos, self.sin, start_pos=start_pos, kv_cache=kv_cache)
        return self.lm_head(self.norm(x))  # [1, seq_len, vocab_size]


# ==============================================================================
# 2. 投机采样核心数学：贪心验收 & 无损 Rejection Sampling（TODO 2）
# ==============================================================================


def verify_and_sample(
    draft_tokens: list[int],
    draft_probs: torch.Tensor,
    target_probs: torch.Tensor,
    greedy: bool = False,
    generator: torch.Generator | None = None,
) -> tuple[list[int], int]:
    """
    逐位核对 K 个草稿 token，返回本轮最终确认的新 token 列表与接受的草稿数。

    参数:
        draft_tokens: 长度为 K 的草稿 token ID 列表 [x_0, ..., x_{K-1}]
        draft_probs:  形状 [K, V]，小模型在每一步给出的概率分布 q_0..q_{K-1}
        target_probs: 形状 [K + 1, V]，大模型 1 次前向给出的全部 K+1 个位置真实概率分布 p_0..p_K
        greedy:       True 为贪心验收；False 为无损随机 Rejection Sampling

    返回:
        (accepted_tokens, num_accepted_drafts):
            - accepted_tokens: 长度为 num_accepted_drafts + 1（最少 1 个，最多 K+1 个）
            - num_accepted_drafts: 本轮草稿被接受的个数（0 <= n <= K）
    """
    # ==========================================================================
    # TODO 2: 实现贪心验收与 Leviathan 无损 Rejection Sampling
    #
    # 情况 A：greedy == True（贪心模式）
    #   - 初始化 accepted: List[int] = []
    #   - 遍历 i, draft_tok in enumerate(draft_tokens):
    #       target_tok = int(torch.argmax(target_probs[i]).item())
    #       if target_tok == draft_tok:
    #           accepted.append(draft_tok)
    #       else:
    #           accepted.append(target_tok)  # 用大模型结果纠正
    #           return accepted, i           # 丢弃后续草稿，立刻返回
    #   - 若循环走完（K 个草稿全猜中！）：
    #       bonus_tok = int(torch.argmax(target_probs[len(draft_tokens)]).item())
    #       accepted.append(bonus_tok)
    #       return accepted, len(draft_tokens)
    #
    # 情况 B：greedy == False（随机 Rejection Sampling — 数学上 100% 无损分布！）
    #   - 初始化 accepted: List[int] = []
    #   - 遍历 i, draft_tok in enumerate(draft_tokens):
    #       p_x = target_probs[i, draft_tok].item()
    #       q_x = draft_probs[i, draft_tok].item()
    #       accept_prob = min(1.0, p_x / max(q_x, 1e-12))
    #       r = torch.rand((), generator=generator).item()
    #       if r < accept_prob:
    #           accepted.append(draft_tok)
    #       else:
    #           # 拒绝！从残差分布 norm(max(0, p_i - q_i)) 重采一个纠正 token
    #           residual = torch.clamp(target_probs[i] - draft_probs[i], min=0.0)
    #           residual = residual / residual.sum()
    #           corr_tok = int(torch.multinomial(residual, 1, generator=generator).item())
    #           accepted.append(corr_tok)
    #           return accepted, i
    #   - 若 K 个草稿全通过：
    #       bonus_tok = int(torch.multinomial(target_probs[len(draft_tokens)], 1, generator=generator).item())
    #       accepted.append(bonus_tok)
    #       return accepted, len(draft_tokens)
    # ==========================================================================
    
    if greedy:
        accepted: list[int] = []
        for i, draft_tok in enumerate(draft_tokens):
            target_tok = int(torch.argmax(target_probs[i]).item())
            if target_tok == draft_tok:
                accepted.append(draft_tok)
            else:
                accepted.append(target_tok)
                return accepted, i
        
        bonus_tok = int(torch.argmax(target_probs[len(draft_tokens)]).item())
        accepted.append(bonus_tok)
        return accepted, len(draft_tokens)
        
    else:
        accepted: list[int] = []
        for i, draft_tok in enumerate(draft_tokens):
            p_x = target_probs[i, draft_tok].item()
            q_x = draft_probs[i, draft_tok].item()
            accept_prob = min(1.0, p_x / max(q_x, 1e-12))
            r = torch.rand((), generator=generator).item()
            if r < accept_prob:
                accepted.append(draft_tok)
            else:
                # 拒绝，从残差分布 norm(max(0, p_i - q_i)) 重采一个纠正 token
                residual = torch.clamp(target_probs[i] - draft_probs[i], min=0.0)
                residual = residual / residual.sum()
                corr_tok = int(torch.multinomial(residual, 1, generator=generator).item())
                accepted.append(corr_tok)
                return accepted, i
        
        bonus_tok = int(torch.multinomial(target_probs[len(draft_tokens)], 1, generator=generator))
        accepted.append(bonus_tok)
        return accepted, len(draft_tokens)

# ==============================================================================
# 3. 完整 Speculative Decoding 主循环 + 双 KV Cache 同步与回滚（TODO 3）
# ==============================================================================


def _logits_to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        return F.softmax(logits, dim=-1)
    return F.softmax(logits / temperature, dim=-1)


@torch.inference_mode()
def speculative_generate(
    target_model: MiniLLM,
    draft_model: MiniLLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    gamma: int = 4,
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[list[int], dict]:
    """
    端到端 Speculative Decoding 推理循环。

    核心不变量（写对 KV Cache 同步的秘诀！）：
      每轮投机循环开始时：
      - confirmed_ids 包含所有已确认 token（prompt + 已生成）
      - cur_len = len(confirmed_ids) - 1
      - target_cache.seq_len == draft_cache.seq_len == cur_len
        （即 confirmed_ids[:-1] 已经写进两个缓存，confirmed_ids[-1] 是本轮待输入的最新 token！）
    """
    greedy = temperature <= 0.0
    t_cfg, d_cfg = target_model.cfg, draft_model.cfg
    target_cache = RollbackKVCache(t_cfg.num_layers, t_cfg.num_kv_heads, t_cfg.max_seq_len, t_cfg.head_dim)
    draft_cache = RollbackKVCache(d_cfg.num_layers, d_cfg.num_kv_heads, d_cfg.max_seq_len, d_cfg.head_dim)

    # 1. Prefill 阶段：先把完整 prompt 灌入两个模型，由 Target 吐出第 1 个确认 token
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)
    t_logits = target_model(prompt_tensor, start_pos=0, kv_cache=target_cache)[0, -1]
    _ = draft_model(prompt_tensor, start_pos=0, kv_cache=draft_cache)

    t_probs0 = _logits_to_probs(t_logits, temperature)
    if greedy:
        first_tok = int(torch.argmax(t_probs0).item())
    else:
        first_tok = int(torch.multinomial(t_probs0, 1, generator=generator).item())

    generated: List[int] = [first_tok]
    confirmed_ids: List[int] = list(prompt_ids) + [first_tok]

    total_drafted = 0
    total_accepted = 0

    # 2. 主循环：此时 target_cache.seq_len == draft_cache.seq_len == len(confirmed_ids) - 1
    while len(generated) < max_new_tokens:
        cur_len = len(confirmed_ids) - 1
        remaining = max_new_tokens - len(generated)
        k = min(gamma, remaining)

        # ======================================================================
        # TODO 3: 实现单轮 Draft 起草 -> Target 并行验证 -> 验收与双缓存回滚
        # 步骤提示:
        #   【Step A: Draft 模型自回归连猜 k 个草稿 token】
        #     - draft_tokens: List[int] = []
        #     - draft_probs_list: List[torch.Tensor] = []
        #     - last_tok = confirmed_ids[-1]
        #     - 遍历 j in range(k):
        #         inp = torch.tensor([[last_tok]], dtype=torch.long)
        #         d_logits = draft_model(inp, start_pos=cur_len + j, kv_cache=draft_cache)[0, -1]
        #         q_j = _logits_to_probs(d_logits, temperature)
        #         next_d = int(torch.argmax(q_j).item()) if greedy else int(torch.multinomial(q_j, 1, generator=generator).item())
        #         draft_tokens.append(next_d)
        #         draft_probs_list.append(q_j)
        #         last_tok = next_d
        #     - draft_probs = torch.stack(draft_probs_list, dim=0)  # [k, V]
        #
        #   【Step B: Target 模型只跑 1 次前向，并行验证全部 k+1 个位置！】
        #     - verify_input = torch.tensor([[confirmed_ids[-1]] + draft_tokens], dtype=torch.long)  # [1, k+1]
        #     - t_verify_logits = target_model(verify_input, start_pos=cur_len, kv_cache=target_cache)[0]  # [k+1, V]
        #     - target_probs = _logits_to_probs(t_verify_logits, temperature)  # [k+1, V]
        #
        #   【Step C: 调用 verify_and_sample 验收】
        #     - new_tokens, num_acc = verify_and_sample(
        #           draft_tokens, draft_probs, target_probs, greedy=greedy, generator=generator
        #       )
        #     - total_drafted += k
        #     - total_accepted += num_acc
        #
        #   【Step D: 双 KV Cache 精确同步与回滚（本关最关键的边界细节！）】
        #     - 本轮确认后，新的缓存有效长度应为 new_cur_len = cur_len + num_acc + 1
        #       （因为 confirmed_ids[-1] 和被接受的 num_acc 个草稿都已进缓存，而 new_tokens[-1] 是下一轮待输入）
        #     - 对 Target：target_cache.rollback(new_cur_len)
        #     - 对 Draft：
        #         * 若 num_acc < k：draft_cache.seq_len (= cur_len + k) >= new_cur_len，
        #           直接 draft_cache.rollback(new_cur_len)！
        #         * 若 num_acc == k（k 个草稿全猜中 + 拿到 Bonus token！）：
        #           此时 draft_cache.seq_len == cur_len + k，比 new_cur_len 少 1 格
        #           （因为最后一个草稿 draft_tokens[-1] 还没喂进 draft_model！），
        #           补跑 1 步 draft_model(torch.tensor([[draft_tokens[-1]]]), start_pos=cur_len + k, kv_cache=draft_cache)
        #           即可让 draft_cache.seq_len 追齐到 new_cur_len！
        #
        #   【Step E: 追加确认 token（注意不要超过 max_new_tokens）】
        #     - take = new_tokens[:remaining]
        #     - generated.extend(take)
        #     - confirmed_ids.extend(take)
        # ======================================================================
        raise NotImplementedError("请先完成 TODO 3: speculative_generate 主循环")

    stats = {
        "total_drafted": total_drafted,
        "total_accepted": total_accepted,
        "accept_rate": total_accepted / max(total_drafted, 1),
    }
    return generated, stats


# ==============================================================================
# 4. 自动化验收单测（含 20,000 次蒙特卡洛分布无损证明 + 100% 贪心对齐）
# ==============================================================================


@torch.inference_mode()
def naive_target_greedy(model: MiniLLM, prompt_ids: list[int], max_new_tokens: int) -> list[int]:
    cfg = model.cfg
    cache = RollbackKVCache(cfg.num_layers, cfg.num_kv_heads, cfg.max_seq_len, cfg.head_dim)
    logits = model(torch.tensor([prompt_ids], dtype=torch.long), start_pos=0, kv_cache=cache)[0, -1]
    tok = int(torch.argmax(logits).item())
    out = [tok]
    for step in range(max_new_tokens - 1):
        logits = model(torch.tensor([[tok]], dtype=torch.long), start_pos=len(prompt_ids) + step, kv_cache=cache)[0, -1]
        tok = int(torch.argmax(logits).item())
        out.append(tok)
    return out


def run_tests() -> None:
    torch.manual_seed(42)
    print("=" * 70)
    print("开始运行阶段 1.13 验收单测（Speculative Decoding + KV Rollback）...")
    print("=" * 70)

    # --- Test 1: RollbackKVCache 回滚与覆盖 ---
    cache = RollbackKVCache(num_layers=2, num_kv_heads=2, max_seq_len=16, head_dim=4)
    k1 = torch.randn(1, 2, 6, 4)
    v1 = torch.randn(1, 2, 6, 4)
    for l in range(2):
        cache.update(l, k1, v1, start_pos=0)
    assert cache.seq_len == 6
    cache.rollback(3)
    assert cache.seq_len == 3
    try:
        cache.rollback(5)
        assert False, "回滚到大于当前 seq_len 的长度应报错"
    except ValueError:
        pass
    print("[PASS] Test 1: RollbackKVCache 回滚与边界校验正确")

    # --- Test 2: 20,000 次蒙特卡洛验证 Rejection Sampling 数学无损性！ ---
    # 故意构造两个差异极大的分布：草稿偏爱 token 0 (0.60)，目标偏爱 token 3 (0.40)
    q_dist = torch.tensor([[0.60, 0.25, 0.10, 0.05]])
    p_dist = torch.tensor([[0.10, 0.20, 0.30, 0.40], [0.25, 0.25, 0.25, 0.25]])
    gen = torch.Generator().manual_seed(1234)
    counts = torch.zeros(4)
    num_trials = 20000
    for _ in range(num_trials):
        draft_tok = int(torch.multinomial(q_dist[0], 1, generator=gen).item())
        accepted, _ = verify_and_sample([draft_tok], q_dist, p_dist, greedy=False, generator=gen)
        counts[accepted[0]] += 1  # 只看第 1 个产出 token 的经验分布
    empirical = counts / num_trials
    max_err = (empirical - p_dist[0]).abs().max().item()
    assert max_err < 0.015, f"Rejection Sampling 分布未收敛到目标分布 p！实测={empirical.tolist()}, 目标={p_dist[0].tolist()}"
    print(
        f"[PASS] Test 2: 20,000 次 Rejection Sampling 无损验证通过！\n"
        f"        草稿分布 q = [0.600, 0.250, 0.100, 0.050]\n"
        f"        目标分布 p = [0.100, 0.200, 0.300, 0.400]\n"
        f"        实测分布   = {[round(x, 3) for x in empirical.tolist()]} (max_err={max_err:.4f})"
    )

    # --- Test 3A: 理想场景（Draft == Target，100% 命中 + Bonus Token 路径） ---
    target = MiniLLM(MiniConfig(num_layers=2)).eval()
    prompt = [3, 12, 7, 25, 9, 41]
    gen_len = 24

    target.forward_calls = 0
    ref_out = naive_target_greedy(target, prompt, max_new_tokens=gen_len)
    naive_calls = target.forward_calls

    target.forward_calls = 0
    spec_out_same, stats_same = speculative_generate(
        target, target, prompt, max_new_tokens=gen_len, gamma=4, temperature=0.0
    )
    # 注：因为这里 draft 和 target 传了同一个对象，单独看 target 调用次数请看 Test 3B；此处重点验证全命中对齐
    assert spec_out_same == ref_out, f"全命中场景输出不一致！{spec_out_same} vs {ref_out}"
    assert stats_same["accept_rate"] == 1.0, f"同模型草稿接受率应为 100%，实际 {stats_same['accept_rate']:.2%}"
    print(f"[PASS] Test 3A: 全命中 + Bonus Token 路径 100% 逐 Token 对齐（接受率 {stats_same['accept_rate']:.0%}）")

    # --- Test 3B: 真实异构双模型（1 层独立小 Draft != 2 层 Target，频繁拒绝 + 回滚） ---
    draft = MiniLLM(MiniConfig(num_layers=1)).eval()
    target.forward_calls = 0
    spec_out_diff, stats_diff = speculative_generate(
        target, draft, prompt, max_new_tokens=gen_len, gamma=4, temperature=0.0
    )
    spec_target_calls = target.forward_calls
    assert spec_out_diff == ref_out, (
        f"异构双模型投机采样与纯 Target 贪心不一致！（常见原因：KV 回滚长度算错）\n"
        f"  Spec: {spec_out_diff}\n  Ref : {ref_out}"
    )

    # 再测一次克隆权重（独立对象）统计真实 Target 前向次数节省
    draft_clone = MiniLLM(MiniConfig(num_layers=2)).eval()
    draft_clone.load_state_dict(target.state_dict())
    target.forward_calls = 0
    spec_out_clone, _ = speculative_generate(
        target, draft_clone, prompt, max_new_tokens=gen_len, gamma=4, temperature=0.0
    )
    assert spec_out_clone == ref_out
    print(
        f"[PASS] Test 3B: 异构双模型频繁拒绝 + KV 回滚 100% 逐 Token 对齐！\n"
        f"        纯 Target 前向次数: {naive_calls} 次 | 理想投机 Target 前向次数: {target.forward_calls} 次 "
        f"(节省 {naive_calls / max(target.forward_calls, 1):.2f}x 大模型调用)"
    )
    print("=" * 70)
    print("恭喜通关阶段 1.13！你已亲手写通 Speculative Decoding 的无损数学与 KV 回滚。")


if __name__ == "__main__":
    run_tests()