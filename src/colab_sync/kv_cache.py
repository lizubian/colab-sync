"""
注意力辅助算子（RoPE 旋转位置编码、GQA KV 扩展）与分页物理 KV Cache 存储池。
"""

import torch
from torch import Tensor

from colab_sync.block_manager import BlockManager


def precompute_rope_freqs(
    head_dim: int, max_seq_len: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    预计算标准 RoPE（Rotary Position Embedding）的 cos / sin 频率查找表。

    参数:
        head_dim: 单个注意力头的维度（需为偶数）
        max_seq_len: 支持的最大序列位置长度
        theta: RoPE 旋转基频（Llama/Qwen2.5 等模型常见 10000.0 或 1000000.0）

    返回:
        (cos, sin)，形状均为 [max_seq_len, head_dim]
    """
    # 计算逆频率 inv_freq_i = 1 / theta^(2i / head_dim)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    positions = torch.arange(max_seq_len).float()
    freqs = torch.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
    # 按 HuggingFace 标准将前半与后半拼接成完整维度 [max_seq_len, head_dim]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将张量最后一维对半切分并旋转为 [-x2, x1]，用于 RoPE 复数旋转计算。"""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, start_pos: int
) -> torch.Tensor:
    """
    对单条连续序列施加 RoPE 位置编码。

    参数:
        x: [batch, num_heads, seq_len, head_dim]
        cos, sin: [max_seq_len, head_dim]
        start_pos: 序列起始绝对位置
    """
    seq_len = x.shape[2]
    if start_pos < 0 or start_pos + seq_len > cos.shape[0]:
        raise ValueError(
            f"RoPE 位置越界: start_pos={start_pos}, seq_len={seq_len}, max_seq_len={cos.shape[0]}"
        )
    cos_slice = cos[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
    sin_slice = sin[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
    return (x * cos_slice) + (rotate_half(x) * sin_slice)


def apply_rope_varlen(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """
    面向变长混合 Batch（Ragged Batch）的向量化 RoPE 位置编码。

    参数:
        x: [T, num_heads, head_dim]（T 为本拍所有请求扁平拼接后的 token 总数）
        cos, sin: [max_seq_len, head_dim]
        positions: [T]（每个 token 在各自所属序列中的绝对位置索引）
    """
    if positions.numel() > 0:
        min_pos = int(positions.min().item())
        max_pos = int(positions.max().item())
        if min_pos < 0 or max_pos >= cos.shape[0]:
            raise ValueError(
                f"RoPE 位置越界: positions 范围 [{min_pos}, {max_pos}], max_seq_len={cos.shape[0]}"
            )
    # 按每个 token 各自的绝对位置查表，广播到 head 维后一次性完成旋转
    cos_p = cos[positions].unsqueeze(1)  # [T, 1, head_dim]
    sin_p = sin[positions].unsqueeze(1)  # [T, 1, head_dim]
    return (x * cos_p) + (rotate_half(x) * sin_p)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA 4D KV 头扩展：[batch, n_kv, seq_len, D] -> [batch, n_kv * n_rep, seq_len, D]。"""
    if n_rep == 1:
        return x
    bsz, n_kv, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv, n_rep, seq_len, head_dim)
        .reshape(bsz, n_kv * n_rep, seq_len, head_dim)
    )


def repeat_kv_3d(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA 3D KV 头扩展（单条序列）：[n_kv, kv_len, D] -> [n_kv * n_rep, kv_len, D]。"""
    if n_rep == 1:
        return x
    n_kv, kv_len, head_dim = x.shape
    return (
        x[:, None, :, :]
        .expand(n_kv, n_rep, kv_len, head_dim)
        .reshape(n_kv * n_rep, kv_len, head_dim)
    )


class PagedKVCache:
    """
    分页物理 KV Cache 存储池，统一管理所有 Transformer 层的 Key/Value 物理块。

    张量布局:
        k_pool / v_pool: [num_layers, num_blocks, num_kv_heads, block_size, head_dim]
    控制面:
        self.manager: 负责页表映射、前缀共享、引用计数与 LRU 驱逐的 BlockManager
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> None:
        self.manager: BlockManager = BlockManager(
            num_blocks=num_blocks, block_size=block_size
        )
        pool_shape: tuple[int, int, int, int, int] = (
            num_layers,
            num_blocks,
            num_kv_heads,
            block_size,
            head_dim,
        )
        self.k_pool: Tensor = torch.zeros(pool_shape, dtype=dtype, device=device)
        self.v_pool: Tensor = torch.zeros(pool_shape, dtype=dtype, device=device)

    def write_tokens(
        self,
        layer_idx: int,
        slots: list[tuple[int, int]],
        k_new: torch.Tensor,
        v_new: torch.Tensor,
    ) -> None:
        """
        将本拍新算出的 KV 写入分配好的物理槽位。

        参数:
            layer_idx: Transformer 层索引
            slots: [(phys_block_id, offset), ...] 物理槽位列表，长度需等于 q_len
            k_new, v_new: 新计算的 KV，形状为 [num_kv_heads, q_len, head_dim]
        """
        if len(slots) != k_new.shape[1] or len(slots) != v_new.shape[1]:
            raise ValueError(
                f"slots 长度 ({len(slots)}) 与 k_new ({k_new.shape[1]}) / v_new ({v_new.shape[1]}) 不一致"
            )
        for i, (phys_block_id, offset) in enumerate(slots):
            self.k_pool[layer_idx, phys_block_id, :, offset, :] = k_new[:, i, :]
            self.v_pool[layer_idx, phys_block_id, :, offset, :] = v_new[:, i, :]

    def read_sequence(
        self, layer_idx: int, seq_id: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        按页表将 seq_id 在指定层分散存储的物理块聚合成连续的历史 KV 张量。

        返回:
            (k_seq, v_seq)，形状均为 [num_kv_heads, seq_len, head_dim]
        """
        block_table = self.manager.block_tables[seq_id]
        seq_len = self.manager.seq_lens[seq_id]

        # 按页表索引取出 [num_seq_blocks, num_kv_heads, block_size, head_dim]，再展平裁剪到真实 seq_len
        k_blocks = self.k_pool[layer_idx, block_table]
        k_seq = k_blocks.transpose(0, 1).reshape(
            k_blocks.shape[1], -1, k_blocks.shape[-1]
        )[:, :seq_len, :]

        v_blocks = self.v_pool[layer_idx, block_table]
        v_seq = v_blocks.transpose(0, 1).reshape(
            v_blocks.shape[1], -1, v_blocks.shape[-1]
        )[:, :seq_len, :]

        return k_seq, v_seq
