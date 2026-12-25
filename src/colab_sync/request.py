"""
请求状态与数据结构定义。

封装单条推理请求的输入 Prompt、已生成输出、采样配置、停止条件以及
Chunked Prefill / Prefix Caching 所需的进度追踪字段（num_computed_tokens）。
"""

from dataclasses import dataclass, field
from enum import Enum

from colab_sync.sampler import SamplingParams


class SeqStatus(Enum):
    """单条请求在调度器中的生命周期状态。"""

    WAITING = "WAITING"    # 排队等待中（尚未分配或被抢占回退）
    RUNNING = "RUNNING"    # 正在推理（Chunked Prefill 或 Decode 阶段）
    FINISHED = "FINISHED"  # 已完成（达到最大长度或命中 EOS 停止符）


@dataclass
class Request:
    """
    推理请求对象，记录一条序列从提交到结束的全部上下文与调度进度。

    核心字段:
        seq_id: 引擎分配的唯一序列 ID
        prompt: 原始用户文本（用于展示日志与调试）
        prompt_ids: 分词后的输入 token ID 列表（可能已套用 Chat Template）
        max_new_tokens: 允许新生成的最大 token 数量
        eos_token_id: 停止 token ID，支持单个 int 或多个 EOS 组成的集合/序列
        sampling_params: 请求级采样参数（为 None 时回退到引擎默认参数）
        output_ids: 目前已生成的新 token ID 列表
        status: 当前调度状态
        num_computed_tokens: 已完成前向计算并写入 KV Cache（或命中前缀缓存）的 token 数
    """

    seq_id: int
    prompt: str
    prompt_ids: list[int]
    max_new_tokens: int
    eos_token_id: int | set[int] | list[int] | tuple[int, ...] | None = None
    sampling_params: SamplingParams | None = None
    output_ids: list[int] = field(default_factory=list)
    status: SeqStatus = SeqStatus.WAITING
    num_computed_tokens: int = 0

    @property
    def all_token_ids(self) -> list[int]:
        """返回截至目前的完整 token 序列（输入 Prompt + 已生成 Output）。"""
        return self.prompt_ids + self.output_ids

    @property
    def total_len(self) -> int:
        """返回当前序列总长度（len(prompt_ids) + len(output_ids)）。"""
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def num_uncomputed_tokens(self) -> int:
        """返回尚未写入 KV Cache 的待计算 token 数（Chunked Prefill 剩余量或 Decode 时的 1）。"""
        return self.total_len - self.num_computed_tokens

    @property
    def is_finished(self) -> bool:
        """判断请求是否已满足停止条件（达到 max_new_tokens 或末尾命中 EOS）。"""
        if len(self.output_ids) >= self.max_new_tokens:
            return True
        if self.eos_token_id is not None and self.output_ids:
            last_tok = self.output_ids[-1]
            if isinstance(self.eos_token_id, int):
                if last_tok == self.eos_token_id:
                    return True
            elif last_tok in self.eos_token_id:
                return True
        return False
