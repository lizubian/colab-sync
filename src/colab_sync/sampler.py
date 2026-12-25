"""
独立推理 Sampler 模块（Repetition Penalty + Temperature + Top-K + Top-P + Multinomial）。

按照工业级推理引擎（vLLM / HuggingFace）标准流水线顺序执行：
    repetition_penalty -> greedy 分支 / temperature -> top_k -> top_p -> softmax -> multinomial
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class SamplingParams:
    """
    采样超参数配置。

    字段:
        temperature: 温度系数，<= 0.0 时走确定性贪心解码（Greedy）
        top_k: Top-K 截断保留的候选词数，<= 0 表示关闭
        top_p: Top-P（Nucleus）累计概率阈值，>= 1.0 表示关闭
        repetition_penalty: 乘性重复惩罚系数，== 1.0 表示不惩罚，> 1.0 抑制历史重复
    """

    temperature: float = 1.0
    top_k: int = -1
    top_p: float = 1.0
    repetition_penalty: float = 1.0


def apply_repetition_penalty(
    logits: torch.Tensor,
    token_history: list[int],
    penalty: float,
) -> torch.Tensor:
    """
    对历史中出现过的 token 施加乘性重复惩罚（CTRL / HuggingFace 标准定义）。

    关键细节：
    - 历史 token 先去重，同一 token 出现多次也仅惩罚 1 次；
    - 正数 logit 除以 penalty、负数 logit 乘以 penalty，确保两者均朝“降低概率”方向变化。
    """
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


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """仅保留分数最高的 top_k 个 token（含并列阈值），其余位置置为 -inf。"""
    if top_k <= 0 or top_k >= logits.shape[-1]:
        return logits

    threshold = torch.topk(logits, top_k).values[-1]
    _ = logits.masked_fill_(logits < threshold, float("-inf"))
    return logits


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """
    Top-P（Nucleus Sampling）过滤：按概率降序累加，保留累计概率首次达到 top_p 的最小集合。

    关键细节：
    - 将移除掩码整体右移 1 格并强制保留第 0 名，避免最高概率单 token 超过 top_p 时
      将全部词表掩蔽为 -inf 导致 Softmax 产生 NaN。
    """
    if top_p >= 1.0:
        return logits

    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    probs = F.softmax(sorted_logits, dim=-1)
    cum_probs = torch.cumsum(probs, dim=-1)

    # 右移 1 格：保留跨过阈值的临界 token 以及排名第 1 的 token
    remove_mask = cum_probs > top_p
    remove_mask[1:] = remove_mask[:-1].clone()
    remove_mask[0] = False

    logits[sorted_indices[remove_mask]] = float("-inf")
    return logits


class Sampler:
    """无状态推理采样器，负责将单条序列的词表 logits 采样为下一个 token ID。"""

    @staticmethod
    def sample(
        logits: torch.Tensor,
        token_history: list[int],
        params: SamplingParams,
        generator: torch.Generator | None = None,
    ) -> int:
        """
        执行完整采样流水线，返回单个采出的 token ID（int）。

        步骤:
            1. 转为 FP32 并克隆，避免原地修改调用方传入的 logits
            2. 施加 repetition_penalty
            3. temperature <= 0.0 时直接贪心 argmax 返回
            4. 温度缩放 -> Top-K 过滤 -> Top-P 过滤 -> Softmax 多项分布抽样
        """
        scores = logits.float().clone()
        scores = apply_repetition_penalty(scores, token_history, params.repetition_penalty)

        if params.temperature <= 0.0:
            return int(torch.argmax(scores).item())

        scores = scores / params.temperature
        scores = apply_top_k(scores, params.top_k)
        scores = apply_top_p(scores, params.top_p)

        probs = torch.softmax(scores, dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def run_tests() -> None:
    """运行 Sampler 模块自带的 4 项验收单测。"""
    print("=" * 65)
    print("开始运行阶段 1.10 验收单测（独立 Sampler 模块）...")
    print("=" * 65)

    # --- Test 1: repetition_penalty 正负值 + 去重验证 ---
    raw = torch.tensor([4.0, 2.0, -3.0, 5.0])
    out = apply_repetition_penalty(raw.clone(), token_history=[0, 0, 0, 2], penalty=2.0)
    expected = torch.tensor([2.0, 2.0, -6.0, 5.0])
    assert torch.allclose(out, expected), f"repetition_penalty 错误: 得到 {out}，期望 {expected}"
    print("[PASS] Test 1: repetition_penalty 正负值缩放与历史去重正确")

    # --- Test 2: Top-K 过滤 ---
    raw_k = torch.tensor([1.0, 5.0, 3.0, 2.0, 4.0])
    out_k = apply_top_k(raw_k.clone(), top_k=2)
    kept_k = [int(i.item()) for i in torch.isfinite(out_k).nonzero(as_tuple=True)[0]]
    assert kept_k == [1, 4], f"Top-K 保留索引错误: 得到 {kept_k}，期望 [1, 4]"
    print("[PASS] Test 2: Top-K 过滤正确")

    # --- Test 3: Top-P 常规截断 + 第 1 名超阈值防 NaN 边界测试 ---
    probs_case1 = torch.tensor([0.50, 0.30, 0.15, 0.05])
    out_p1 = apply_top_p(probs_case1.log(), top_p=0.70)
    kept_p1 = [int(i.item()) for i in torch.isfinite(out_p1).nonzero(as_tuple=True)[0]]
    assert kept_p1 == [0, 1], f"Top-P 常规截断错误: 得到 {kept_p1}，期望 [0, 1]"

    probs_case2 = torch.tensor([0.03, 0.95, 0.02])
    out_p2 = apply_top_p(probs_case2.log(), top_p=0.50)
    kept_p2 = [int(i.item()) for i in torch.isfinite(out_p2).nonzero(as_tuple=True)[0]]
    assert kept_p2 == [1], f"Top-P 单头超阈值边界错误: 得到 {kept_p2}，期望 [1]"
    assert not torch.isnan(F.softmax(out_p2, dim=-1)).any(), "Top-P 边界情况下 Softmax 出现 NaN！"
    print("[PASS] Test 3: Top-P 常规截断与防全空 NaN 边界保护全部正确")

    # --- Test 4: 完整 Sampler 流水线（Greedy + 过滤禁采 + 惩罚翻盘） ---
    logits = torch.tensor([10.0, 9.0, 1.0, -5.0])
    tok_greedy = Sampler.sample(
        logits,
        token_history=[0],
        params=SamplingParams(temperature=0.0, repetition_penalty=1.5),
    )
    assert tok_greedy == 1, f"Greedy + repetition_penalty 结果错误: 得到 {tok_greedy}，期望 1"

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
