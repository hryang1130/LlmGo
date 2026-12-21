"""逐层定位与 HF 的数值分歧：embed、每层输出、final norm、logits，以及 decode 首步逐层。

用法: python -m experiment.M0.debug_layers --model models/Qwen3-0.6B
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from engine.cache import BlockManager, KVCache, SequenceKV
from engine.models.qwen3 import KVBatch, Qwen3ForCausalLM


def _new_state(cfg: dict):
    kv = KVCache(cfg["num_hidden_layers"], 64, 256,
                 cfg["num_key_value_heads"], cfg["head_dim"])
    seq = SequenceKV(BlockManager(64, 256))
    return kv, seq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--prompt", default="The capital of France is")
    args = ap.parse_args()

    with open(os.path.join(args.model, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    ids = tok.encode(args.prompt, return_tensors="pt")
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    ours = Qwen3ForCausalLM.from_pretrained(args.model, device="cpu", dtype=torch.float32)
    dev = torch.device("cpu")

    captured: dict[str, torch.Tensor] = {}

    def hook(name):
        def f(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[name] = t.detach().clone()
        return f

    handles = [hf.model.embed_tokens.register_forward_hook(hook("embed"))]
    handles += [layer.register_forward_hook(hook(f"layer{i}"))
                for i, layer in enumerate(hf.model.layers)]
    handles.append(hf.model.norm.register_forward_hook(hook("norm")))

    with torch.no_grad():
        hf_logits = hf(ids).logits[:, -1]
        for h in handles:
            h.remove()

        # --- prefill 逐层 ---
        kv, seq = _new_state(cfg)
        hidden = ours.embed_tokens(ids)
        print(f"embed   max|d| = {(hidden - captured['embed']).abs().max().item():.6f}")
        slots = torch.stack([seq.append_slots(ids.shape[1])])
        kb = KVBatch.build([seq], slots, "prefill", dev)
        pos = torch.arange(ids.shape[1]).unsqueeze(0)
        worst = (None, 0.0)
        for i, layer in enumerate(ours.layers):
            hidden = layer(hidden, pos, i, kv, kb)
            d = (hidden - captured[f"layer{i}"]).abs().max().item()
            if d > worst[1]:
                worst = (i, d)
            if d > 0.05 or i in (0, len(ours.layers) - 1):
                print(f"layer{i:<3} max|d| = {d:.6f}")
        print(f"worst layer: {worst[0]} err={worst[1]:.6f}")
        print(f"norm    max|d| = "
              f"{(ours.norm(hidden) - captured['norm']).abs().max().item():.6f}")
        logits = ours.lm_head(ours.norm(hidden)[:, -1:])[:, -1]
        print(f"logits  max|d| = {(logits - hf_logits).abs().max().item():.6f}  "
              f"top1 ours={int(logits.argmax())} hf={int(hf_logits.argmax())}")

        # --- decode 首步逐层（teacher forcing）---
        print("--- decode step 0 (layer-wise) ---")
        kv2, seq2 = _new_state(cfg)
        prefix = ids.clone()
        ours_l = ours(prefix, kv2, [seq2], "prefill")[:, -1]
        nxt = ours_l.argmax().unsqueeze(0).unsqueeze(0)
        prompt_len = prefix.shape[1]
        ref = hf(torch.cat([prefix, nxt], dim=1)).logits[:, -1]
        dec = ours(nxt, kv2, [seq2], "decode")[:, -1]
        print(f"decode logits max|d| = {(dec - ref).abs().max().item():.6f} "
              f"top1 ours={int(dec.argmax())} hf={int(ref.argmax())} "
              f"(pos={prompt_len}, num_tokens={seq2.num_tokens})")


if __name__ == "__main__":
    main()
