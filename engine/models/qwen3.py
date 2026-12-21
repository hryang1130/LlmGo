"""Qwen3 前向实现（自研，加载 HF 权重）。

M0: batch=1 单请求。M1: 支持批量 decode（每条序列独立页表 + 有效长度 mask），
prefill 支持单序列整段或分块追加，调度策略由调用方决定。

张量流：
hidden [B, T, hidden] -> q/k/v proj -> 逐头 QK-RMSNorm -> RoPE
-> 写分页 KV -> SDPA attention（prefill 用局部 K/V + causal；
decode 从页池 gather + 长度 mask）-> o_proj -> 残差 -> MLP。
权重 key 与 HF 去 "model." 前缀后一一对应。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch
import torch.nn as nn

from ..cache import KVCache, SequenceKV
from ..layers import RMSNorm, RotaryEmbedding, prefix_chunk_attention, sdpa_attention


@dataclass
class KVBatch:
    """一次 forward 的 KV 视图。

    slots       [B, T]  本次要写的物理槽（所有层共用同一组槽，每层写自己的池切片）
    mode        "prefill" | "decode"
    block_tables[B, P]  仅 decode 用：每条序列的页表（右侧 padding 复用页 0，被 mask 屏蔽）
    seq_lens    [B]     仅 decode 用：各序列已写入的 token 数（含本步）
    prefix_pages       仅 prefill 用：已写入缓存的历史 token 所在物理页（设备张量，全部层共用）
    prefix_len         仅 prefill 用：历史 token 数（不含当前块）
    """

    slots: torch.Tensor
    mode: str
    block_tables: torch.Tensor | None = None
    seq_lens: torch.Tensor | None = None
    prefix_pages: torch.Tensor | None = None
    prefix_len: int = 0
    prefix_attention: str = "padded"  # padded | split

    @staticmethod
    def build(
        seqs: list[SequenceKV], slots: torch.Tensor, mode: str, device: torch.device
    ) -> "KVBatch":
        if mode == "decode":
            max_pages = max(1, max(len(s.block_table) for s in seqs))
            bt = torch.zeros((len(seqs), max_pages), dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                if s.block_table:
                    bt[i, : len(s.block_table)] = torch.tensor(
                        s.block_table, dtype=torch.long, device=device
                    )
            seq_lens = torch.tensor([s.num_tokens for s in seqs], dtype=torch.long, device=device)
            return KVBatch(slots=slots, mode=mode, block_tables=bt, seq_lens=seq_lens)
        assert len(seqs) == 1, "prefill 一次处理一条序列"
        total = seqs[0].num_tokens
        past = total - slots.shape[1]
        if past:
            # 页表转设备张量一次，所有层复用；因果可见性由 padding + causal SDPA 保证。
            pages = torch.tensor(seqs[0].block_table, dtype=torch.long, device=device)
            return KVBatch(slots, mode, prefix_pages=pages, prefix_len=past)
        return KVBatch(slots=slots, mode=mode)


class Qwen3Attention(nn.Module):
    def __init__(self, cfg: dict, rotary: RotaryEmbedding) -> None:
        super().__init__()
        hidden = cfg["hidden_size"]
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg.get("head_dim", hidden // self.num_heads)
        self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=False)
        eps = cfg.get("rms_norm_eps", 1e-6)
        self.q_norm = RMSNorm(self.head_dim, eps)
        self.k_norm = RMSNorm(self.head_dim, eps)
        self.rotary = rotary

    def forward(
        self,
        hidden: torch.Tensor,  # [B, T, hidden]
        positions: torch.Tensor,  # [B, T]
        layer_idx: int,
        kv_cache: KVCache,
        kb: KVBatch,
    ) -> torch.Tensor:
        B, T, _ = hidden.shape
        q = self.q_proj(hidden).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(hidden).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden).view(B, T, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self.rotary(q, positions)
        k = self.rotary(k, positions)

        # 写分页 KV：本次 forward 的 B*T 个 token 各自落到 slots 指定的物理槽
        kv_cache.write(
            layer_idx,
            kb.slots.reshape(-1),
            k.reshape(-1, self.num_kv_heads, self.head_dim),
            v.reshape(-1, self.num_kv_heads, self.head_dim),
        )

        if kb.mode == "prefill":
            if kb.prefix_len:
                past = kb.prefix_len
                if kb.prefix_attention == "split":
                    keys, values = kv_cache.gather(layer_idx, kb.prefix_pages, past)
                    out = prefix_chunk_attention(
                        q, keys[None], values[None], k, v
                    )
                else:
                    keys, values = kv_cache.gather(layer_idx, kb.prefix_pages, past + T)
                    # 因果对齐：当前块的 query 对应总序列的最后 T 行。q 前面补 past 行零后，
                    # 方阵 causal SDPA 与“显式 [T, past+T] 掩码”数学等价，且走快路径。
                    q_pad = torch.cat(
                        [q.new_zeros((B, past, self.num_heads, self.head_dim)), q], dim=1
                    )
                    out = sdpa_attention(q_pad, keys[None], values[None], causal=True)[:, past:]
            else:
                out = sdpa_attention(q, k, v, causal=True)
        else:
            assert T == 1, "decode 每步每序列只进 1 个 token"
            k_all, v_all = kv_cache.gather_batched(layer_idx, kb.block_tables, kb.seq_lens)
            mask = torch.arange(k_all.shape[1], device=k_all.device).unsqueeze(0) < \
                kb.seq_lens.unsqueeze(1)  # [B, Lmax]
            out = sdpa_attention(
                q, k_all, v_all, causal=False, attn_mask=mask.unsqueeze(1)
            )
        return self.o_proj(out.reshape(B, T, self.num_heads * self.head_dim))


class Qwen3MLP(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        hidden = cfg["hidden_size"]
        inter = cfg["intermediate_size"]
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: dict, rotary: RotaryEmbedding) -> None:
        super().__init__()
        eps = cfg.get("rms_norm_eps", 1e-6)
        self.self_attn = Qwen3Attention(cfg, rotary)
        self.mlp = Qwen3MLP(cfg)
        self.input_layernorm = RMSNorm(cfg["hidden_size"], eps)
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], eps)

    def forward(self, hidden, positions, layer_idx, kv_cache, kb):
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden), positions, layer_idx, kv_cache, kb
        )
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class Qwen3ForCausalLM(nn.Module):
    def __init__(
        self,
        cfg: dict,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        prefix_attention: str = "padded",
    ) -> None:
        super().__init__()
        if prefix_attention not in ("padded", "split"):
            raise ValueError(f"未知 prefix_attention: {prefix_attention}")
        self.cfg = cfg
        self.prefix_attention = prefix_attention
        hidden = cfg["hidden_size"]
        rotary = RotaryEmbedding(
            cfg.get("head_dim", hidden // cfg["num_attention_heads"]),
            cfg["max_position_embeddings"],
            cfg.get("rope_theta", 1_000_000.0),
            device=device,
        )
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], hidden)
        self.layers = nn.ModuleList(
            Qwen3DecoderLayer(cfg, rotary) for _ in range(cfg["num_hidden_layers"])
        )
        self.norm = RMSNorm(hidden, cfg.get("rms_norm_eps", 1e-6))
        self.lm_head = nn.Linear(hidden, cfg["vocab_size"], bias=False)
        if cfg.get("tie_word_embeddings", False):
            self.lm_head.weight = self.embed_tokens.weight
        self.to(device=device, dtype=dtype)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        prefix_attention: str = "padded",
    ):
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        model = cls(cfg, device=device, dtype=dtype, prefix_attention=prefix_attention)
        state = _load_safetensors_state(model_path)
        missing, unexpected = model.load_state_dict(_strip_prefix(state), strict=False)
        missing = [k for k in missing if k != "lm_head.weight" or not cfg.get("tie_word_embeddings")]
        if missing or unexpected:
            raise RuntimeError(f"权重未对齐 missing={missing} unexpected={unexpected}")
        model.eval()
        return model

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,  # [B, T]
        kv_cache: KVCache,
        seqs: list[SequenceKV],
        mode: str = "prefill",
        logits_to_keep: int | None = None,
    ) -> torch.Tensor | None:
        """返回 logits。

        logits_to_keep=None 时返回全部位置 [B, T, vocab]（兼容旧调用与单测）；
        正整数 k 只对最后 k 个位置做 norm + lm_head，返回 [B, k, vocab]；
        0 表示中间分块不需要 logits，直接返回 None，省掉不必要的投影。

        slots 由这里统一分配：每次 forward 只按 token 数递增一次，所有层共用。
        M0 曾把 slot 分配放进每层 attention，导致 num_tokens 按层数放大。
        """
        B, T = input_ids.shape
        assert len(seqs) == B, "seqs 与 batch 维必须一一对应"
        if logits_to_keep is not None and (logits_to_keep < 0 or logits_to_keep > T):
            raise ValueError(f"logits_to_keep={logits_to_keep} 越界（序列长度 {T}）")
        dev = self.device
        hidden = self.embed_tokens(input_ids)

        if mode == "prefill":
            past = seqs[0].num_tokens
            positions = torch.arange(past, past + T, device=dev).unsqueeze(0).expand(B, T)
        else:
            assert T == 1, "decode 每步 1 token"
            positions = torch.tensor(
                [[s.num_tokens] for s in seqs], dtype=torch.long, device=dev
            )

        slots = torch.stack([s.append_slots(T) for s in seqs]).to(dev)  # [B, T]
        kb = KVBatch.build(seqs, slots, mode, dev)
        kb.prefix_attention = self.prefix_attention
        for i, layer in enumerate(self.layers):
            hidden = layer(hidden, positions, i, kv_cache, kb)
        if logits_to_keep is not None:
            if logits_to_keep == 0:
                return None
            hidden = hidden[:, -logits_to_keep:]
        return self.lm_head(self.norm(hidden))

    def num_kv_pages_needed(self, num_tokens: int, page_size: int) -> int:
        return -(-num_tokens // page_size)


def _strip_prefix(state: dict) -> dict:
    return {k[len("model."):] if k.startswith("model.") else k: v for k, v in state.items()}


def _load_safetensors_state(model_path: str) -> dict:
    from safetensors.torch import load_file

    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            index = json.load(f)
        state: dict = {}
        for shard in sorted(set(index["weight_map"].values())):
            state.update(load_file(os.path.join(model_path, shard)))
        return state
    return load_file(os.path.join(model_path, "model.safetensors"))
