"""Qwen3 前向实现（自研，加载 HF 权重）。

M0 约束：batch=1（连续批在 M1 引入）。张量流：
hidden [1, T, hidden] -> q/k/v proj -> 逐头 QK-RMSNorm -> RoPE
-> 写分页 KV -> SDPA attention -> o_proj -> 残差 -> MLP。
权重 key 与 HF 去 "model." 前缀后一一对应。
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn as nn

from ..cache import KVCache, SequenceKV
from ..layers import RMSNorm, RotaryEmbedding, sdpa_attention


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
        hidden: torch.Tensor,  # [1, T, hidden]
        positions: torch.Tensor,  # [1, T]
        layer_idx: int,
        kv_cache: KVCache,
        seq_kv: SequenceKV,
        slots: torch.Tensor,  # [T] 本次 forward 所有层共用的物理槽
        is_prefill: bool,
    ) -> torch.Tensor:
        B, T, _ = hidden.shape
        assert B == 1, "M0 仅支持 batch=1"
        q = self.q_proj(hidden).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(hidden).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(hidden).view(B, T, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q = self.rotary(q, positions)
        k = self.rotary(k, positions)

        kv_cache.write(layer_idx, slots, k[0], v[0])

        if is_prefill:
            out = sdpa_attention(q, k, v, causal=True)
        else:
            k_all, v_all = kv_cache.gather(
                layer_idx, seq_kv.block_table, seq_kv.num_tokens
            )
            out = sdpa_attention(q, k_all.unsqueeze(0), v_all.unsqueeze(0), causal=False)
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

    def forward(self, hidden, positions, layer_idx, kv_cache, seq_kv, slots, is_prefill):
        hidden = hidden + self.self_attn(
            self.input_layernorm(hidden), positions, layer_idx,
            kv_cache, seq_kv, slots, is_prefill,
        )
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return hidden


class Qwen3ForCausalLM(nn.Module):
    def __init__(self, cfg: dict, device: str = "cpu", dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.cfg = cfg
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
    def from_pretrained(cls, model_path: str, device: str = "cpu", dtype: torch.dtype = torch.float32):
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        model = cls(cfg, device=device, dtype=dtype)
        state = _load_safetensors_state(model_path)
        missing, unexpected = model.load_state_dict(_strip_prefix(state), strict=False)
        missing = [k for k in missing if k != "lm_head.weight" or not cfg.get("tie_word_embeddings")]
        if missing or unexpected:
            raise RuntimeError(f"权重未对齐 missing={missing} unexpected={unexpected}")
        model.eval()
        return model

    def num_kv_pages_needed(self, num_tokens: int, page_size: int) -> int:
        return -(-num_tokens // page_size)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,  # [1, T]
        positions: torch.Tensor,  # [1, T]
        kv_cache: KVCache,
        seq_kv: SequenceKV,
        is_prefill: bool,
    ) -> torch.Tensor:
        """返回最后一个位置的 logits [1, vocab]。"""
        hidden = self.embed_tokens(input_ids)
        T = input_ids.shape[1]
        # 物理槽每次 forward 只分配一次，所有层共用（每层各自写自己的 KV 池切片）
        slots = seq_kv.append_slots(T).to(hidden.device)
        for i, layer in enumerate(self.layers):
            hidden = layer(hidden, positions, i, kv_cache, seq_kv, slots, is_prefill)
        hidden = self.norm(hidden[:, -1:, :])
        return self.lm_head(hidden)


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
