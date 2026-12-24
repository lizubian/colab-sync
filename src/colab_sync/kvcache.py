

from collections import deque
import math

import torch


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
    if start_pos < 0 or start_pos + seq_len > cos.shape[0]:
        raise ValueError(
            f"RoPE 位置越界: start_pos={start_pos}, seq_len={seq_len}, max_seq_len={cos.shape[0]}"
        )
    cos_slice = cos[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
    sin_slice = sin[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(0)
    return (x * cos_slice) + (rotate_half(x) * sin_slice)

def repeat_kv_3d(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """将单条序列的 KV 扩展为与 Q 同头数：[n_kv, kv_len, D] -> [n_heads, kv_len, D]"""
    if n_rep == 1:
        return x
    n_kv, kv_len, head_dim = x.shape
    return x[:, None, :, :].expand(n_kv, n_rep, kv_len, head_dim).reshape(n_kv * n_rep, kv_len, head_dim)

def apply_rope_varlen(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """
    面向变长混合 Batch 的向量化 RoPE！
    参数:
        x: [T, num_heads, head_dim]（T 是本拍所有请求拼起来的 token 总数）
        cos, sin: [max_seq_len, head_dim]
        positions: [T]（每个 token 在各自序列里的绝对位置）
    """
    if positions.numel() > 0:
        min_pos = int(positions.min().item())
        max_pos = int(positions.max().item())
        if min_pos < 0 or max_pos >= cos.shape[0]:
            raise ValueError(
                f"RoPE 位置越界: positions 范围 [{min_pos}, {max_pos}], max_seq_len={cos.shape[0]}"
            )
    cos_p = cos[positions].unsqueeze(1)  # [T, 1, head_dim]
    sin_p = sin[positions].unsqueeze(1)  # [T, 1, head_dim]
    x1, x2 = x.chunk(2, dim=-1)
    rot = torch.cat([-x2, x1], dim=-1)
    return (x * cos_p) + (rot * sin_p)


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
        if num_blocks <= 0 or block_size <= 0:
            raise ValueError(
                f"num_blocks ({num_blocks}) 和 block_size ({block_size}) 必须为正整数"
            )
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: deque[int] = deque(range(num_blocks))
        self.block_tables: dict[int, list[int]] = {}
        self.seq_lens: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def can_allocate(self, seq_id: int, num_tokens: int) -> bool:
        if num_tokens < 0:
            raise ValueError(f"num_tokens 不能为负数: {num_tokens}")
        old_len = self.seq_lens.get(seq_id, 0)
        existing_blocks = len(self.block_tables.get(seq_id, []))
        needed_blocks = math.ceil((old_len + num_tokens) / self.block_size)
        return (needed_blocks - existing_blocks) <= len(self.free_blocks)

    def allocate_slots(self, seq_id: int, num_tokens: int) -> list[tuple[int, int]]:
        if num_tokens < 0:
            raise ValueError(f"num_tokens 不能为负数: {num_tokens}")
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
