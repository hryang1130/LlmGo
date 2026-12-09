"""定位 decode 分歧：全量重算 vs 缓存 decode vs HF。

三个数：
1. ours 全量重算(prefix2) vs HF(prefix2)   -> 前向数学是否正确
2. ours 缓存 decode vs ours 全量重算       -> 缓存路径是否与重算一致
3. 缓存里的 K/V vs 重新算出的 K/V           -> 写入/读取顺序是否正确
"""

from __future__ import annotations

import json
import os

import torch

from .cache import BlockManager, KVCache, SequenceKV
from .models.qwen3 import Qwen3ForCausalLM


def main() -> None:
    model_path = os.environ.get("MODEL", "models/Qwen3-0.6B")
    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    ids = tok.encode("The capital of France is", return_tensors="pt")
    hf = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    hf.eval()
    ours = Qwen3ForCausalLM.from_pretrained(model_path, device="cpu", dtype=torch.float32)

    def new_state():
        return (KVCache(cfg["num_hidden_layers"], 64, 256,
                        cfg["num_key_value_heads"], cfg["head_dim"]),
                SequenceKV(BlockManager(64, 256)))

    with torch.no_grad():
        # 1) 全量重算
        nxt = int(hf(ids).logits[0, -1].argmax())
        prefix2 = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
        kv_a, seq_a = new_state()
        logits_full = ours(prefix2, torch.arange(prefix2.shape[1]).unsqueeze(0),
                           kv_a, seq_a, True)
        logits_hf = hf(prefix2).logits[:, -1]
        print(f"[1] full-recompute vs HF : {(logits_full - logits_hf).abs().max().item():.6f}")

        # 2) 缓存 decode
        kv_b, seq_b = new_state()
        ours(ids, torch.arange(ids.shape[1]).unsqueeze(0), kv_b, seq_b, True)
        logits_dec = ours(torch.tensor([[nxt]]), torch.tensor([[ids.shape[1]]]),
                          kv_b, seq_b, False)
        print(f"[2] cache-decode vs full : {(logits_dec - logits_full).abs().max().item():.6f}")

        # 3) 缓存 K/V vs 同模块重新算出的 K/V
        layer0 = ours.layers[0]
        k_cached, _ = kv_b.gather(0, seq_b.block_table, ids.shape[1] + 1)
        # 重新计算 layer0 的 k（走同一模块，独立 state）
        from .layers import sdpa_attention  # noqa: F401

        h0 = layer0.input_layernorm(ours.embed_tokens(ids))
        q = layer0.self_attn.q_proj(h0).view(1, -1, 16, 128)
        k = layer0.self_attn.k_proj(h0).view(1, -1, 8, 128)
        k = layer0.self_attn.k_norm(k)
        k = layer0.self_attn.rotary(k, torch.arange(ids.shape[1]).unsqueeze(0))
        print(f"[3] cached-K vs recomputed-K (first {ids.shape[1]} rows): "
              f"{(k_cached[:ids.shape[1]] - k[0]).abs().max().item():.6f}")

        # 4) 打印 decode token 的 q/k 与 HF 侧注意力输出的对比
        print(f"[4] block_table={seq_b.block_table} num_tokens={seq_b.num_tokens}")
        print(f"    cache k shape per layer: {kv_b.k.shape}")


if __name__ == "__main__":
    main()
