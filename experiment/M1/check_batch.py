"""M1 数值验收：批量 decode 必须与逐条 decode 完全一致。

方法：
  A) 参考：4 条不同长度的 prompt 各自独立 prefill + N 步单条 decode，记录每步 logits；
  B) 待测：同样 4 条同时 prefill，然后每步做一次批量 decode（每条 1 token）；
  逐步比 max|Δlogits| 与 argmax 是否一致。

为什么这个检查必要：批量 decode 从页池 gather，若页表/有效长度算错，
不同序列的 KV 会互相串味，greedy token 立刻分叉。M0 的 num_tokens 重复
递增 bug 就是这类错误。

用法:
  python -m experiment.M1.check_batch --model models/Qwen3-0.6B --steps 8
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from engine.config import EngineConfig
from engine.core import ModelCore

PROMPTS = [
    "The capital of France is",
    "用一句话解释 KV cache 的作用：",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n",
    # 跨页长 prompt：> 256 token，强制 batch 里出现页表长度不一致
    "In a distributed inference system, the scheduler must decide which requests to admit "
    "based on remaining KV cache pages, and it must reclaim those pages when a request is "
    "cancelled or finishes early. " * 12,
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--page-size", type=int, default=256)
    ap.add_argument("--num-pages", type=int, default=64)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--out-dir", default="out/experiments")
    args = ap.parse_args()

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[args.dtype]
    core = ModelCore(EngineConfig(model_path=args.model, device=args.device, dtype=dtype,
                                  page_size=args.page_size, num_pages=args.num_pages))
    tok = core.tokenizer
    ids_list = [tok.encode(p) for p in PROMPTS]
    print(f"prompt token lens: {[len(x) for x in ids_list]}  device={args.device} dtype={args.dtype}")

    steps = args.steps
    # ---- A) 逐条 decode（参考）----
    ref_logits: list[list[torch.Tensor]] = [[] for _ in PROMPTS]
    for i, ids in enumerate(ids_list):
        seq = core.new_seq()
        lg = core.prefill(seq, ids)
        for _ in range(steps):
            ref_logits[i].append(lg.clone())
            lg = core.decode([seq], [int(lg.argmax())])[0]
        seq.release()
    free_after_a = core.num_free_pages

    # ---- B) 批量 decode（待测，复用同一页池：物理页被重用，脏数据会被 mask 掉吗？）----
    seqs = [core.new_seq() for _ in PROMPTS]
    lg = [core.prefill(s, ids) for s, ids in zip(seqs, ids_list)]
    batch_logits: list[list[torch.Tensor]] = [[] for _ in PROMPTS]
    t0 = time.perf_counter()
    for _ in range(steps):
        for i in range(len(PROMPTS)):
            batch_logits[i].append(lg[i].clone())
        toks = [int(x.argmax()) for x in lg]
        lg = core.decode(seqs, toks)
    batch_time = time.perf_counter() - t0
    for s in seqs:
        s.release()
    free_after_b = core.num_free_pages

    # ---- 比对 ----
    worst = 0.0
    mismatches = []
    for i in range(len(PROMPTS)):
        for step in range(steps):
            a, b = ref_logits[i][step], batch_logits[i][step]
            d = (a - b).abs().max().item()
            worst = max(worst, d)
            if int(a.argmax()) != int(b.argmax()):
                mismatches.append({"prompt": i, "step": step,
                                   "ref": int(a.argmax()), "batch": int(b.argmax())})

    report = {
        "device": args.device,
        "dtype": args.dtype,
        "page_size": args.page_size,
        "num_pages": args.num_pages,
        "prompt_token_lens": [len(x) for x in ids_list],
        "steps": steps,
        "max_abs_logit_diff": worst,
        "argmax_mismatches": mismatches,
        "batch_decode_sec": batch_time,
        "free_pages_after_ref": free_after_a,
        "free_pages_after_batch": free_after_b,
        "free_pages_total": core.num_total_pages,
        "passed": not mismatches and free_after_b == core.num_total_pages,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"batch-check-{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"max|Δlogits| = {worst:.6f}   argmax mismatches = {len(mismatches)}")
    print(f"页账：ref 后空闲 {free_after_a} / batch 后空闲 {free_after_b} / 总 {core.num_total_pages}")
    print(f"{'PASS' if report['passed'] else 'FAIL'}  报告: {path}")
    if mismatches:
        print(json.dumps(mismatches[:10], ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
