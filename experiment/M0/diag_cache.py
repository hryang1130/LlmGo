"""decode 缓存的三个一致性检查（M0 定位 num_tokens 重复递增时用的脚本，保留）。

1. ours 全量重算 vs HF            -> 前向数学是否正确
2. ours 缓存 decode vs 全量重算   -> 缓存路径是否与重算一致
3. 缓存里的 K/V vs 重新算出的 K/V -> 写入/读取顺序是否正确

用法: MODEL=models/Qwen3-0.6B python -m experiment.M0.diag_cache
"""

from __future__ import annotations

import json
import os

import torch

from engine.cache import BlockManager, KVCache, SequenceKV
from engine.models.qwen3 import Qwen3ForCausalLM

DEV = torch.device("cpu")


def _new_state(cfg: dict):
    kv = KVCache(cfg["num_hidden_layers"], 64, 256,
                 cfg["num_key_value_heads"], cfg["head_dim"])
    return kv, SequenceKV(BlockManager(64, 256))


def main() -> None:
    model_path = os.environ.get("MODEL", "models/Qwen3-0.6B")
    with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    ids = tok.encode("The capital of France is", return_tensors="pt")
    hf = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32).eval()
    ours = Qwen3ForCausalLM.from_pretrained(model_path, device="cpu", dtype=torch.float32)

    with torch.no_grad():
        nxt = int(hf(ids).logits[0, -1].argmax())

        kv_a, seq_a = _new_state(cfg)
        logits_full = ours(torch.cat([ids, torch.tensor([[nxt]])], dim=1),
                           kv_a, [seq_a], "prefill")[0, -1]
        logits_hf = hf(torch.cat([ids, torch.tensor([[nxt]])], dim=1)).logits[0, -1]
        print(f"[1] full-recompute vs HF  : {(logits_full - logits_hf).abs().max().item():.6f}")

        kv_b, seq_b = _new_state(cfg)
        ours(ids, kv_b, [seq_b], "prefill")
        logits_dec = ours(torch.tensor([[nxt]]), kv_b, [seq_b], "decode")[0, -1]
        print(f"[2] cache-decode vs full  : {(logits_dec - logits_full).abs().max().item():.6f}")

        layer0 = ours.layers[0]
        k_cached, _ = kv_b.gather(0, seq_b.block_table, ids.shape[1] + 1)
        h0 = layer0.input_layernorm(ours.embed_tokens(ids))
        k = layer0.self_attn.k_norm(
            layer0.self_attn.k_proj(h0).view(1, -1, ours.cfg["num_key_value_heads"],
                                             layer0.self_attn.head_dim)
        )
        k = layer0.self_attn.rotary(k, torch.arange(ids.shape[1]).unsqueeze(0))
        print(f"[3] cached-K vs recomputed-K : "
              f"{(k_cached[:ids.shape[1]] - k[0]).abs().max().item():.6f}")
        print(f"[4] block_table={seq_b.block_table} num_tokens={seq_b.num_tokens}")


if __name__ == "__main__":
    main()
