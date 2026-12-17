"""单卡引擎内干扰实验。固定 Decode 步注入一条长输入，不计网络或分词。"""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import json
import platform
import shutil
import statistics
import tempfile
import time
import traceback
from pathlib import Path

import torch

from .config import EngineConfig
from .core import ModelCore
from .models import Qwen3ForCausalLM


def probe(core, ids, chunk):
    """整段/分块走相同的后继 token，单独检查每步 logits。"""
    seq = core.new_seq()
    try:
        for i in range(0, len(ids), chunk):
            last = core.prefill(seq, ids[i:i+chunk])
        result = [last.float().clone()]
        for token in ids[:8]:
            result.append(core.decode([seq], [token])[0].float().clone())
        assert seq.num_tokens == len(ids) + 8
        return torch.stack(result)
    finally:
        seq.release()


def run_case(core, prompts, long_ids, chunk, steps=32, inject_after=4):
    seqs = [core.new_seq() for _ in prompts]
    long_seq = core.new_seq()
    sync = torch.cuda.synchronize if core.device.type == "cuda" else lambda: None
    clock = time.perf_counter
    values, prefill_ms, outputs = [], [], []
    cursor, first, ready = 0, None, None
    try:
        tokens = [int(core.prefill(s, p).argmax()) for s, p in zip(seqs, prompts)]
        sync()
        if core.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = prev = clock()
        for step in range(steps):
            if step >= inject_after and cursor < len(long_ids) and chunk:
                if first is None:
                    first = prev
                part = long_ids[cursor:cursor+chunk]
                t0 = clock()
                logits = core.prefill(long_seq, part)
                cursor += len(part)
                if cursor == len(long_ids):
                    long_token = int(logits.argmax())
                del logits
                sync()
                end = clock()
                if cursor == len(long_ids):
                    ready = (end - first) * 1000
                prefill_ms.append((end - t0) * 1000)
            tokens = core.decode(seqs, tokens).argmax(dim=-1).tolist()
            end = clock()
            outputs.append(tokens)
            values.append((end - prev) * 1000)
            prev = end
        assert not chunk or ready is not None
        return dict(chunk=chunk, intervals_ms=values, prefill_ms=prefill_ms,
                    max_gap_ms=max(values[inject_after:]), long_first_ms=ready,
                    long_token=long_token if chunk else None, short_ids=outputs,
                    short_decode_tok_s=steps*len(prompts)/(prev-start),
                    peak_mib=torch.cuda.max_memory_allocated()/2**20
                    if core.device.type == "cuda" else None)
    finally:
        for seq in [*seqs, long_seq]:
            seq.release()
        assert core.num_free_pages == core.num_total_pages


@torch.inference_mode()
def experiment(core, prompts, long_ids, output, rounds=3):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sizes = [0, len(long_ids), 512]
    assert len(long_ids) > 512 and rounds >= 3
    gpu = core.device.type == "cuda"
    info = dict(device=torch.cuda.get_device_name() if gpu else "cpu",
                cuda=torch.version.cuda, torch=str(torch.__version__),
                python=platform.python_version(), dtype=str(core.config.dtype),
                total_pages=core.num_total_pages, page_size=core.config.page_size,
                batch=len(prompts), input_lengths=list(map(len,prompts)),
                long_length=len(long_ids), steps=32, inject_after=4,
                rounds=rounds, policy="engine only, greedy, fixed steps, no EOS")
    def save(name, data):
        (output/name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")
    save("manifest.json", info)
    save("inputs.json", dict(short=prompts, long=long_ids))
    print(info, flush=True)
    full = probe(core, long_ids, len(long_ids))
    split = probe(core, long_ids, 512)
    check = dict(finite=bool(torch.isfinite(full).all() & torch.isfinite(split).all()),
                 max_abs=float((full-split).abs().max()),
                 relative_l2=float((full-split).norm()/full.norm().clamp_min(1e-7)),
                 top1_matches=int((full.argmax(-1)==split.argmax(-1)).sum()),
                 positions=len(full), free_pages=core.num_free_pages)
    save("check.json", check)
    print("CHECK", check, flush=True)
    if not check["finite"] or check["relative_l2"] > .05:
        raise RuntimeError("分块数值偏差过大，停止计时")
    print("开始预热，随后按轮换顺序执行", rounds * len(sizes), "组测量", flush=True)
    for size in sizes:
        run_case(core, prompts, long_ids, size, steps=12)
    rows = []
    with (output/"runs.jsonl").open("w", encoding="utf8") as fp:
        for batch in range(rounds):
            order = sizes[batch % 3:] + sizes[:batch % 3]
            for size in order:
                row = run_case(core, prompts, long_ids, size)
                row["repeat"] = batch
                fp.write(json.dumps(row)+"\n")
                fp.flush()
                rows.append(row)
                print("run", batch+1, "chunk", size, "max gap ms", round(row["max_gap_ms"],2), flush=True)
    summary = {}
    for size in sizes:
        group = [r for r in rows if r["chunk"] == size]
        summary[str(size)] = {k: round(statistics.median(r[k] for r in group),3)
                              for k in ("max_gap_ms","long_first_ms","short_decode_tok_s","peak_mib")
                              if group[0][k] is not None}
    summary["same_short_tokens"] = all(r["short_ids"]==rows[0]["short_ids"] for r in rows)
    summary["same_long_token"] = len({r["long_token"] for r in rows if r["chunk"]}) == 1
    summary["free_pages"] = core.num_free_pages
    save("summary.json", summary)
    print("RESULT", json.dumps(summary), flush=True)
    return summary


def run_gpu(model_path, path, rounds):
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA，请使用魔搭 GPU 环境。仅验证流程可加 --smoke-test")
    print("GPU", torch.cuda.get_device_name(), "PyTorch", torch.__version__, flush=True)
    if model_path is None:
        from modelscope import snapshot_download
        print("正在加载 Qwen/Qwen3-0.6B，首次运行需要下载权重", flush=True)
        model_path = snapshot_download("Qwen/Qwen3-0.6B", allow_patterns=[
            "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
            "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json"])
    cfg = Path(model_path) / "config.json"
    (path/"model_config.sha256").write_text(hashlib.sha256(cfg.read_bytes()).hexdigest())
    torch.manual_seed(17)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    core = ModelCore(EngineConfig(str(model_path), device="cuda", dtype=dtype, num_pages=64))
    def prompt(label, n):
        sample = ("Example " + str(label) + ". A server reads a document and answers a question. "
                  "Explain how an inference engine allocates and releases KV cache pages.\n")
        ids = core.tokenizer.encode(sample, add_special_tokens=False)
        return (ids*(n//len(ids)+1))[:n]
    return experiment(core, [prompt(i, 128) for i in range(4)], prompt(5, 2048), path, rounds)


def smoke_test(path, rounds):
    """离线跑同样的跨页、调度和结果写入流程，使用小型随机权重。"""
    from safetensors.torch import save_file
    print("CPU_SMOKE · 本地随机小模型，仅验证正确性和流程", flush=True)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.manual_seed(17)
    cfg = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
               num_attention_heads=4, num_key_value_heads=2, head_dim=8,
               vocab_size=64, max_position_embeddings=4096, rms_norm_eps=1e-6,
               tie_word_embeddings=False)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp)/"config.json").write_text(json.dumps(cfg), encoding="utf8")
        save_file(Qwen3ForCausalLM(cfg).state_dict(), str(Path(tmp)/"model.safetensors"))
        core = ModelCore(EngineConfig(tmp))
    return experiment(core, [[i]*128 for i in range(4)], [5]*2048, path, rounds)


def report(path, summary, rounds):
    check = json.loads((path/"check.json").read_text())
    rows = [json.loads(s) for s in (path/"runs.jsonl").read_text().splitlines()]
    if len(rows) != 3 * rounds:
        raise RuntimeError("结果条数不完整")
    print("\n三轮或多轮中位数（引擎内固定步数）")
    fields = ["chunk", "max_gap_ms", "long_first_ms", "short_decode_tok_s", "peak_mib"]
    with (path/"summary.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        print("  chunk     最大停顿(ms)    长请求首token(ms)    短请求tok/s")
        for key in ("0", "2048", "512"):
            r = summary[key]
            writer.writerow(dict(chunk=key, **r))
            print(f"{key:>7} {r['max_gap_ms']:>15.3f} {str(r.get('long_first_ms','-')):>19} {r['short_decode_tok_s']:>15.3f}")
    ok = (check["finite"] and check["top1_matches"] == check["positions"]
          and summary["same_short_tokens"] and summary["same_long_token"]
          and check["free_pages"] == summary["free_pages"] == 64)
    if ok:
        a, b = summary["2048"], summary["512"]
        print(f"相对整段，分块的最大停顿变化 {(b['max_gap_ms']/a['max_gap_ms']-1):+.1%}，"
              f"长请求首 token 时间变化 {(b['long_first_ms']/a['long_first_ms']-1):+.1%}")
    else:
        print("REVIEW_REQUIRED · 输出或页数不一致，请先检查 check.json 和 summary.json")
    return ok


def main():
    ap = argparse.ArgumentParser(description="LlmGo 单卡长输入干扰实验，默认从魔搭加载 Qwen3-0.6B")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--model", help="使用本地 HF 权重目录，跳过下载")
    mode.add_argument("--smoke-test", action="store_true", help="CPU 随机小模型离线自检")
    ap.add_argument("--out", type=Path, help="保存结果的父目录，默认当前目录")
    ap.add_argument("--rounds", type=int, default=3, help="每个场景的测量次数，至少 3")
    args = ap.parse_args()
    if args.rounds < 3:
        ap.error("--rounds 至少为 3")
    if not __debug__:
        ap.error("请移除 -O 参数，保留页回收等断言")
    label = "cpu_smoke" if args.smoke_test else "gpu"
    path = (args.out or Path.cwd()) / f"llmgo_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    path.mkdir(parents=True, exist_ok=False)
    print("输出目录", path.resolve(), flush=True)
    try:
        versions = {}
        for pkg in ("torch", "modelscope", "safetensors", "transformers"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = None
        versions.update(mode=label, model="random" if args.smoke_test else
                        ("local" if args.model else "Qwen/Qwen3-0.6B"),
                        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (path/"versions.json").write_text(json.dumps(versions, indent=2), encoding="utf8")
        if args.smoke_test:
            summary = smoke_test(path, args.rounds)
        else:
            summary = run_gpu(args.model, path, args.rounds)
        ok = report(path, summary, args.rounds)
    except (Exception, KeyboardInterrupt):
        (path/"error.txt").write_text(traceback.format_exc(), encoding="utf8")
        print("LLMGO_FAILED · 请查看诊断包中的 error.txt", flush=True)
        raise
    finally:
        archive = shutil.make_archive(str(path)+"_results", "zip", path)
        print("结果包", archive, flush=True)
    print("LLMGO_COMPLETE" if ok else "REVIEW_REQUIRED", label)


if __name__ == "__main__":
    main()
