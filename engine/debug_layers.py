"""逐层定位与 HF 的数值分歧：embed、每层输出、final norm、logits。

用法: python -m engine.debug_layers --model models/Qwen3-0.6B
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from .cache import BlockManager, KVCache, SequenceKV
from .models.qwen3 import Qwen3ForCausalLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--prompt", default="The capital of France is")
    args = ap.parse_args()

    with open(os.path.join(args.model, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    keys = ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
            "head_dim", "max_position_embeddings", "rope_theta", "rms_norm_eps",
            "tie_word_embeddings", "attention_bias", "rope_scaling", "sliding_window"]
    print("config:", {k: cfg.get(k) for k in keys})

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok.encode(args.prompt, return_tensors="pt")
    print("prompt ids:", ids.tolist())

    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    hf.eval()
    ours = Qwen3ForCausalLM.from_pretrained(args.model, device="cpu", dtype=torch.float32)

    captured: dict[str, torch.Tensor] = {}

    def hook(name):
        def f(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[name] = t.detach().clone()
        return f

    handles = [hf.model.embed_tokens.register_forward_hook(hook("embed"))]
    for i, layer in enumerate(hf.model.layers):
        handles.append(layer.register_forward_hook(hook(f"layer{i}")))
    handles.append(hf.model.norm.register_forward_hook(hook("norm")))

    with torch.no_grad():
        hf_logits = hf(ids).logits[:, -1]
        for h in handles:
            h.remove()

        hidden = ours.embed_tokens(ids)
        print(f"embed   max|d| = {(hidden - captured['embed']).abs().max().item():.6f}")

        bm = BlockManager(64, 256)
        kv = KVCache(cfg["num_hidden_layers"], 64, 256,
                     cfg["num_key_value_heads"], cfg["head_dim"])
        seq = SequenceKV(bm)
        pos = torch.arange(ids.shape[1]).unsqueeze(0)
        worst = (None, 0.0)
        p_slots = seq.append_slots(ids.shape[1])
        for i, layer in enumerate(ours.layers):
            hidden = layer(hidden, pos, i, kv, seq, p_slots, True)
            d = (hidden - captured[f"layer{i}"]).abs().max().item()
            if d > worst[1]:
                worst = (i, d)
            if d > 0.05 or i == 0 or i == len(ours.layers) - 1:
                print(f"layer{i:<3} max|d| = {d:.6f}")
        print(f"worst layer: {worst[0]} err={worst[1]:.6f}")

        hidden_n = ours.norm(hidden)
        print(f"norm    max|d| = {(hidden_n - captured['norm']).abs().max().item():.6f}")
        logits = ours.lm_head(hidden_n[:, -1:])[:, -1]
        diff = (logits - hf_logits).abs()
        print(f"logits  max|d| = {diff.max().item():.6f}  "
              f"top1 ours={int(logits.argmax())} hf={int(hf_logits.argmax())}")

        # --- decode 路径：teacher forcing 逐步比对 ---
        print("--- decode steps (teacher forcing) ---")
        bm2 = BlockManager(64, 256)
        kv2 = KVCache(cfg["num_hidden_layers"], 64, 256,
                      cfg["num_key_value_heads"], cfg["head_dim"])
        seq2 = SequenceKV(bm2)
        prefix = ids.clone()
        pos = torch.arange(prefix.shape[1]).unsqueeze(0)
        ours_l = ours(prefix, pos, kv2, seq2, True)
        for step in range(6):
            ref = hf(prefix).logits[:, -1]
            d = (ours_l - ref).abs().max().item()
            print(f"step{step}: max|d|={d:.6f} "
                  f"top1 ours={int(ours_l.argmax())} hf={int(ref.argmax())}")

            nxt = ours_l.argmax().unsqueeze(0).unsqueeze(0)
            if step == 0:  # 逐层定位：第 1 个 decode step（token nxt，位置 len(prefix)）
                prompt_len = prefix.shape[1]
                prefix2 = torch.cat([prefix, nxt], dim=1)
                cap2: dict[str, torch.Tensor] = {}

                def hook2(i):
                    def f(_m, _inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        cap2[f"L{i}"] = t[:, -1:].detach().clone()
                    return f

                hs = [hf.model.layers[i].register_forward_hook(hook2(i))
                      for i in range(len(hf.model.layers))]
                hf(prefix2)
                for h in hs:
                    h.remove()

                h_dec = ours.embed_tokens(nxt)
                d_slots = seq2.append_slots(1)
                worst = (None, 0.0)
                for i, layer in enumerate(ours.layers):
                    h_dec = layer(h_dec, torch.tensor([[prompt_len]]),
                                  i, kv2, seq2, d_slots, False)
                    dd = (h_dec - cap2[f"L{i}"]).abs().max().item()
                    if dd > worst[1]:
                        worst = (i, dd)
                    if i < 3 or dd > 0.01:
                        print(f"  decode layer{i:<3} max|d|={dd:.6f}")
                print(f"  decode worst layer={worst[0]} err={worst[1]:.6f}")
                return

            prefix = torch.cat([prefix, nxt], dim=1)
            ours_l = ours(nxt, torch.tensor([[prefix.shape[1] - 1]]), kv2, seq2, False)


if __name__ == "__main__":
    main()
