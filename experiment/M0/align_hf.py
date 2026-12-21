"""M0 验收：与 HF transformers 逐步对齐 logits。

对每条 prompt 做贪心生成（默认 32 token），逐步比较本引擎与 HF 的
logits：最大绝对误差、top-1 一致率、首个分歧位置。结果写 JSON。

用法：
    python -m experiment.M0.align_hf --model models/Qwen3-0.6B --tokens 32
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from engine.config import EngineConfig
from engine.llm import LLM, SamplingParams

PROMPTS = [
    "The capital of France is",
    "用一句话解释 KV cache：",
    "1 + 1 =",
]


def hf_greedy_logits(model_path: str, prompt: str, n_tokens: int) -> list[torch.Tensor]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    try:  # transformers>=5 用 dtype=，4.x 用 torch_dtype=
        hf = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    except TypeError:
        hf = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float32)
    hf.eval()
    ids = tok.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        out = hf.generate(
            ids,
            max_new_tokens=n_tokens,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=tok.eos_token_id,
        )
    return list(out.scores)  # 每步 [1, vocab]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    llm = LLM(EngineConfig(model_path=args.model))
    report = {
        "model": args.model,
        "n_tokens": args.tokens,
        "device": "cpu",
        "dtype": "float32",
        "torch": torch.__version__,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prompts": [],
    }

    for prompt in PROMPTS:
        ref_logits = hf_greedy_logits(args.model, prompt, args.tokens)
        got_logits: list[torch.Tensor] = []
        ids = list(
            llm.generate(
                prompt,
                SamplingParams(max_tokens=args.tokens),
                logits_hook=lambda _i, t: got_logits.append(t.detach().clone())),
        )
        steps = []
        first_diff = None
        for i, (ref, got) in enumerate(zip(ref_logits, got_logits)):
            max_abs = float((ref - got).abs().max())
            top1_match = int(ref.argmax(-1)[0]) == int(got.argmax(-1)[0])
            if not top1_match and first_diff is None:
                first_diff = i
            steps.append({"step": i, "max_abs_err": round(max_abs, 6), "top1_match": top1_match})
        top1_rate = sum(s["top1_match"] for s in steps) / max(len(steps), 1)
        report["prompts"].append({
            "prompt": prompt,
            "gen_token_ids": ids,
            "gen_text": llm.tokenizer.decode(ids),
            "top1_rate": top1_rate,
            "first_divergence_step": first_diff,
            "worst_max_abs_err": max(s["max_abs_err"] for s in steps),
            "steps": steps,
        })
        print(f"[{prompt[:20]}...] top1={top1_rate:.3f} "
              f"worst_err={report['prompts'][-1]['worst_max_abs_err']:.6f} "
              f"first_diff={first_diff}")

    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[2] / "out" / "experiments"
        / f"align-hf-{time.strftime('%Y%m%d-%H%M%S')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"报告已写入 {out_path}")


if __name__ == "__main__":
    main()
