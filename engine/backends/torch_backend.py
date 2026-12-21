"""Torch 参考后端：SDPA attention + 分页 KV gather（M0/M1 的现有实现）。"""

from __future__ import annotations

import torch

from ..layers import prefix_chunk_attention, sdpa_attention
from .base import AttentionBackend


class TorchBackend(AttentionBackend):
    name = "torch"
    supported_kv_cache_dtypes = frozenset({"bf16"})
    supported_cuda_graph = frozenset({"off"})

    def _write(self, layer_idx, kv_cache, kb, k, v):
        kv_cache.write(
            layer_idx,
            kb.slots.reshape(-1),
            k.reshape(-1, k.shape[2], k.shape[3]),
            v.reshape(-1, v.shape[2], v.shape[3]),
        )

    def prefill(self, q, k, v, *, layer_idx, kv_cache, kb):
        B, T, Hq, _ = q.shape
        self._write(layer_idx, kv_cache, kb, k, v)
        if kb.prefix_len:
            past = kb.prefix_len
            if kb.prefix_attention == "split":
                keys, values = kv_cache.gather(layer_idx, kb.prefix_pages, past)
                return prefix_chunk_attention(q, keys[None], values[None], k, v)
            keys, values = kv_cache.gather(layer_idx, kb.prefix_pages, past + T)
            # 因果对齐：q 前补 past 行零后，方阵 causal SDPA 与显式掩码数学等价。
            q_pad = torch.cat([q.new_zeros((B, past, Hq, q.shape[3])), q], dim=1)
            return sdpa_attention(q_pad, keys[None], values[None], causal=True)[:, past:]
        return sdpa_attention(q, k, v, causal=True)

    def decode(self, q, k, v, *, layer_idx, kv_cache, kb):
        self._write(layer_idx, kv_cache, kb, k, v)
        k_all, v_all = kv_cache.gather_batched(layer_idx, kb.block_tables, kb.seq_lens)
        mask = torch.arange(k_all.shape[1], device=k_all.device).unsqueeze(0) < \
            kb.seq_lens.unsqueeze(1)
        return sdpa_attention(q, k_all, v_all, causal=False, attn_mask=mask.unsqueeze(1))
