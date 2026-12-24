"""
阶段 1.10 实战：手写独立推理 Sampler 模块（Repetition Penalty + Temperature + Top-K + Top-P）

学习目标：
1. 实现工业级推理引擎（vLLM / SGLang）的标准采样流水线：
   repetition_penalty -> temperature -> top_k -> top_p -> multinomial
2. 避开采样实现里最经典的 3 个坑：
   - 历史重复 token 只应惩罚一次（不是出现 N 次就罚 N 次）
   - 负值 logit 的惩罚方向与正值相反（正数除、负数乘）
   - Top-P 必须向右移位 1 格，保证即使第 1 名概率已超过 p 也不会把所有词全过滤成 NaN
3. 完成后可直接接入阶段 1.9 的 MiniLLMEngine.step()，替换掉原来的 torch.argmax()

Colab CPU 使用方式：
1. 补全标注了 `TODO 1` ~ `TODO 4` 的代码
2. 运行脚本，看到 4 项单测全部 PASS 即通关！
"""

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F


@dataclass
class SamplingParams:
    temperature: float = 1.0          # <= 0.0 表示纯贪心（Greedy）
    top_k: int = -1                   # <= 0 表示关闭 Top-K
    top_p: float = 1.0                # >= 1.0 表示关闭 Top-P
    repetition_penalty: float = 1.0   # == 1.0 表示不惩罚


# ==============================================================================
# 1. 重复惩罚（TODO 1）
# ==============================================================================


def apply_repetition_penalty(
    logits: torch.Tensor,
    token_history: List[int],
    penalty: float,
) -> torch.Tensor:
    """
    对历史中出现过的 token 施加乘性重复惩罚（CTRL / HuggingFace 标准定义）。

    参数:
        logits: 一维浮点张量，形状 [vocab_size]
        token_history: 该请求目前为止的所有 token ID（prompt_ids + output_ids）
        penalty: 惩罚系数（> 1.0 抑制重复，== 1.0 不处理）

    返回:
        修改后的 logits，形状 [vocab_size]
    """
    # ==========================================================================
    # TODO 1: 实现 repetition_penalty
    # 提示:
    #   1. 若 penalty == 1.0 或 len(token_history) == 0，直接返回 logits
    #   2. 先对 token_history 去重（例如 list(set(token_history))）——
    #      关键细节：同一 token 在历史中出现 5 次，repetition_penalty 也只惩罚 1 次！
    #   3. 取出历史 token 对应的分数 scores = logits[unique_ids]
    #   4. 正数除以 penalty，负数乘以 penalty：
    #        scores = torch.where(scores > 0, scores / penalty, scores * penalty)
    #   5. 写回 logits[unique_ids] = scores 并返回 logits
    # ==========================================================================
    if penalty <= 0.0:
        raise ValueError(f"repetition_penalty 必须大于 0，收到: {penalty}")
    if penalty == 1.0 or len(token_history) == 0:
        return logits

    unique_ids = torch.tensor(
        list(set(token_history)),
        dtype=torch.long,
        device=logits.device,
    )

    scores = logits[unique_ids]      
    scores = torch.where(scores > 0, scores / penalty, scores * penalty)
    logits[unique_ids] = scores      

    return logits


# ==============================================================================
# 2. Top-K 过滤（TODO 2）
# ==============================================================================


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """
    只保留分数最高的 top_k 个 token，其余位置置为 -inf。
    """
    # ==========================================================================
    # TODO 2: 实现 Top-K 过滤
    # 提示:
    #   1. 若 top_k <= 0 或 top_k >= logits.shape[-1]，直接返回 logits
    #   2. 用 torch.topk(logits, top_k).values[-1] 找到第 k 大的阈值 threshold
    #   3. 将所有小于 threshold 的位置置为 float("-inf") 并返回
    # ==========================================================================

    if top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    
    threshold = torch.topk(logits, top_k).values[-1]
    logits.masked_fill_(logits < threshold, float("-inf"))
    return logits

# ==============================================================================
# 3. Top-P (Nucleus) 过滤（TODO 3）
# ==============================================================================


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    按概率从大到小累加，只保留累计概率刚好达到 top_p 的最小候选集合，其余置为 -inf。
    """
    # ==========================================================================
    # TODO 3: 实现 Top-P (Nucleus Sampling) 过滤
    # 步骤提示:
    #   1. 若 top_p >= 1.0，直接返回 logits
    #   2. 降序排序：sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    #   3. 计算概率与前缀累计和：
    #        probs = F.softmax(sorted_logits, dim=-1)
    #        cum_probs = torch.cumsum(probs, dim=-1)
    #   4. 构造需要过滤掉的掩码（经典坑点！）：
    #        remove_mask = cum_probs > top_p
    #      注意：如果第 1 名概率本身就 > top_p，直接过滤会把所有词都变成 -inf（导致 softmax 出 NaN）！
    #      正确做法是把 remove_mask 整体向右移动 1 格，保证跨过阈值的那个 token 和第 1 名一定被保留：
    #        remove_mask[1:] = remove_mask[:-1].clone()
    #        remove_mask[0] = False
    #   5. 把被过滤位置的原索引对应 logits 置为 float("-inf")：
    #        logits[sorted_indices[remove_mask]] = float("-inf")
    #      并返回 logits
    # ==========================================================================
    if top_p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)

    remove_mask = cum_probs > top_p
    remove_mask[1:] = remove_mask[:-1].clone()
    remove_mask[0] = False

    logits[sorted_indices[remove_mask]] = float("-inf")

    return logits

# ==============================================================================
# 4. 完整 Sampler 流水线（TODO 4）
# ==============================================================================


class Sampler:
    """
    可无缝接入阶段 1.9 MiniLLMEngine 的独立采样器。
    """

    @staticmethod
    def sample(
        logits: torch.Tensor,
        token_history: List[int],
        params: SamplingParams,
        generator: Optional[torch.Generator] = None,
    ) -> int:
        """
        执行完整采样流水线，返回单个采出的 token ID（int）。
        """
        # ======================================================================
        # TODO 4: 串联完整采样流水线
        # 顺序要求（与 vLLM / HuggingFace 保持一致）:
        #   1. 先转 FP32 并克隆，避免原地修改调用方传入的 logits：
        #        scores = logits.float().clone()
        #   2. 施加 repetition_penalty：
        #        scores = apply_repetition_penalty(scores, token_history, params.repetition_penalty)
        #   3. 处理贪心分支：
        #        若 params.temperature <= 0.0，直接返回 int(torch.argmax(scores).item())
        #   4. 温度缩放：
        #        scores = scores / params.temperature
        #   5. 依次做 Top-K 和 Top-P 过滤：
        #        scores = apply_top_k(scores, params.top_k)
        #        scores = apply_top_p(scores, params.top_p)
        #   6. Softmax 转概率分布，并用 torch.multinomial(probs, num_samples=1, generator=generator)
        #      抽样返回 int
        # ======================================================================
        scores = logits.float().clone()
        scores = apply_repetition_penalty(scores, token_history, params.repetition_penalty)

        if params.temperature <= 0.0:
            return int(torch.argmax(scores).item())

        scores = scores / params.temperature

        scores = apply_top_k(scores, params.top_k)
        scores = apply_top_p(scores, params.top_p)

        probs = torch.softmax(scores, dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=generator).item())



# ==============================================================================
# 5. 自动化验收单测（Colab CPU 1 秒跑完）
# ==============================================================================


def run_tests() -> None:
    print("=" * 65)
    print("开始运行阶段 1.10 验收单测（独立 Sampler 模块）...")
    print("=" * 65)

    # --- Test 1: repetition_penalty 正负值 + 去重验证 ---
    raw = torch.tensor([4.0, 2.0, -3.0, 5.0])
    # token 0 在历史中出现 3 次，但 repetition_penalty 只能惩罚 1 次！
    out = apply_repetition_penalty(raw.clone(), token_history=[0, 0, 0, 2], penalty=2.0)
    expected = torch.tensor([2.0, 2.0, -6.0, 5.0])
    assert torch.allclose(out, expected), f"repetition_penalty 错误: 得到 {out}，期望 {expected}"
    print("[PASS] Test 1: repetition_penalty 正负值缩放与历史去重正确")

    # --- Test 2: Top-K 过滤 ---
    raw_k = torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0])
    out_k = apply_top_k(raw_k.clone(), top_k=2)
    kept_k = torch.isfinite(out_k).nonzero(as_tuple=True)[0].tolist()
    assert kept_k == [1, 4], f"Top-K 保留索引错误: 得到 {kept_k}，期望 [1, 4]"
    print("[PASS] Test 2: Top-K 过滤正确")

    # --- Test 3: Top-P 常规截断 + 第 1 名超阈值防 NaN 边界测试 ---
    # 构造精准概率分布 [0.5, 0.3, 0.15, 0.05]（通过 log 概率作为 logits）
    probs_case1 = torch.tensor([0.50, 0.30, 0.15, 0.05])
    out_p1 = apply_top_p(probs_case1.log(), top_p=0.70)
    # 0.50 < 0.70，加上 0.30 达到 0.80 >= 0.70 -> 必须保留索引 0 和 1，过滤 2 和 3
    kept_p1 = torch.isfinite(out_p1).nonzero(as_tuple=True)[0].tolist()
    assert kept_p1 == [0, 1], f"Top-P 常规截断错误: 得到 {kept_p1}，期望 [0, 1]"

    # 边界测试：第 1 名概率 0.95 已经大于 top_p=0.50 -> 必须保留第 1 名，绝不能全变 -inf！
    probs_case2 = torch.tensor([0.03, 0.95, 0.02])
    out_p2 = apply_top_p(probs_case2.log(), top_p=0.50)
    kept_p2 = torch.isfinite(out_p2).nonzero(as_tuple=True)[0].tolist()
    assert kept_p2 == [1], f"Top-P 单头超阈值边界错误: 得到 {kept_p2}，期望 [1]"
    assert not torch.isnan(F.softmax(out_p2, dim=-1)).any(), "Top-P 边界情况下 Softmax 出现 NaN！"
    print("[PASS] Test 3: Top-P 常规截断与防全空 NaN 边界保护全部正确")

    # --- Test 4: 完整 Sampler 流水线（Greedy + 过滤禁采 + 惩罚翻盘） ---
    logits = torch.tensor([10.0, 9.0, 1.0, -5.0])

    # 4A: temperature=0 走纯贪心，但 token 0 被 repetition_penalty=1.5 压成 6.67 < 9.0 -> 应选 token 1
    tok_greedy = Sampler.sample(
        logits,
        token_history=[0],
        params=SamplingParams(temperature=0.0, repetition_penalty=1.5),
    )
    assert tok_greedy == 1, f"Greedy + repetition_penalty 结果错误: 得到 {tok_greedy}，期望 1"

    # 4B: 随机采样 1000 次，开启 top_k=2，确认被过滤的 token 2、3 出现次数严格为 0
    gen = torch.Generator().manual_seed(42)
    counts = [0, 0, 0, 0]
    params_stoch = SamplingParams(temperature=0.8, top_k=2, top_p=0.95, repetition_penalty=1.0)
    for _ in range(1000):
        tok = Sampler.sample(logits, token_history=[], params=params_stoch, generator=gen)
        counts[tok] += 1
    assert counts[2] == 0 and counts[3] == 0, f"Top-K 被屏蔽的 token 竟然被采出来了！counts={counts}"
    assert counts[0] > counts[1] > 0, f"采样分布不符合预期: counts={counts}"
    print(f"[PASS] Test 4: 完整 Sampler 流水线正确（1000 次抽样分布 counts={counts}）")
    print("=" * 65)
    print("恭喜通关阶段 1.10！你现在可以把 Sampler 直接替换进阶段 1.9 引擎的 argmax 了。")


if __name__ == "__main__":
    run_tests()