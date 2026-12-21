"""基础算子：RMSNorm、RoPE、attention。

数值约定与 HF Qwen3 完全一致（M0 对齐用）：
- RMSNorm：FP32 求平方均值 -> rsqrt(mean(x^2)+eps) -> 转回输入 dtype -> 乘权重
- RoPE：rotate_half 风格，前一半与后一半配对，cos/sin 表 [max_position, head_dim]
- attention：M0 走 torch SDPA（enable_gqa），M2 起换 flash-attn / 融合路径
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        var = x32.pow(2).mean(-1, keepdim=True)
        x32 = x32 * torch.rsqrt(var + self.eps)
        return self.weight * x32.to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_position: int,
        theta: float = 1_000_000.0,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
        )
        t = torch.arange(max_position, device=device).float()
        freqs = torch.outer(t, inv_freq)  # [P, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [P, D]，与 HF 一致
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: [B, T, H, D]，positions: [B, T] 逻辑位置。"""
        cos = self.cos[positions].unsqueeze(2).to(x.dtype)  # [B, T, 1, D]
        sin = self.sin[positions].unsqueeze(2).to(x.dtype)
        return x * cos + self._rotate_half(x) * sin


def prefix_chunk_attention(
    q: torch.Tensor,  # [B, T, Hq, D]
    k_prefix: torch.Tensor,  # [B, P, Hkv, D]
    v_prefix: torch.Tensor,
    k_cur: torch.Tensor,  # [B, T, Hkv, D]
    v_cur: torch.Tensor,
) -> torch.Tensor:
    """前缀分块 attention：当前 T 个 query 看完整前缀 P + 当前块（因果）。

    等价于把 q 前补 P 行零后做方阵 causal SDPA，但只计算当前 T 行的 attention，
    避免 P^2 规模的无效计算；T 较小时（如 128）优势明显。
    """
    B, T, Hq, D = q.shape
    Hkv = k_cur.shape[2]
    if Hq != Hkv:
        rep = Hq // Hkv
        k_cur = k_cur.repeat_interleave(rep, dim=2)
        v_cur = v_cur.repeat_interleave(rep, dim=2)
        k_prefix = k_prefix.repeat_interleave(rep, dim=2)
        v_prefix = v_prefix.repeat_interleave(rep, dim=2)
    scale = D ** -0.5
    qh = q.transpose(1, 2)  # [B, Hq, T, D]
    kh_cur = k_cur.transpose(1, 2)
    vh_cur = v_cur.transpose(1, 2)
    kh_pref = k_prefix.transpose(1, 2)
    vh_pref = v_prefix.transpose(1, 2)

    scores_pref = torch.matmul(qh, kh_pref.transpose(-1, -2)).float() * scale
    scores_cur = torch.matmul(qh, kh_cur.transpose(-1, -2)).float() * scale
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
    scores_cur = scores_cur.masked_fill(causal, float("-inf"))
    scores = torch.cat([scores_pref, scores_cur], dim=-1)
    weights = torch.softmax(scores, dim=-1).to(q.dtype)
    P = k_prefix.shape[1]
    out = (
        torch.matmul(weights[..., :P], vh_pref)
        + torch.matmul(weights[..., P:], vh_cur)
    )
    return out.transpose(1, 2)  # [B, T, Hq, D]


def sdpa_attention(
    q: torch.Tensor,  # [B, Tq, Hq, D]
    k: torch.Tensor,  # [B, Tk, Hkv, D]
    v: torch.Tensor,
    causal: bool,
    attn_mask: torch.Tensor | None = None,  # [B, Tq, Tk] bool，True = 参与注意力
) -> torch.Tensor:
    """SDPA 包装，内部转 [B, H, T, D] 并启用 GQA。

    attn_mask 用于批量 decode：不同序列的有效 KV 长度不同，超出部分
    （分页池里的脏数据）必须屏蔽。
    """
    qh = q.transpose(1, 2)
    kh = k.transpose(1, 2)
    vh = v.transpose(1, 2)
    mask = None if attn_mask is None else attn_mask.unsqueeze(1)  # [B, 1, Tq, Tk]
    out = F.scaled_dot_product_attention(
        qh, kh, vh,
        attn_mask=mask,
        is_causal=causal and mask is None,
        enable_gqa=(q.shape[2] != k.shape[2]),
    )
    return out.transpose(1, 2)  # [B, Tq, Hq, D]
