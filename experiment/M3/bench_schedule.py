"""M3 混合调度对照实验：naive / fixed / adaptive。

在引擎内用真实 ModelCore + Scheduler 跑固定轨迹：4 条短请求各自生成
``inject_after`` 个 token 后提交 1 条长输入，由调度器按不同策略推进到全部完成，
对比短请求 ITL 与长请求 TTFT。不经过 HTTP 与分词，口径与 M4 干扰实验一致。

用法（仓库根目录）：
  python -m experiment.M3.bench_schedule                     # 魔搭 GPU，默认 Qwen3-0.6B
  python -m experiment.M3.bench_schedule --model models/Qwen3-0.6B
  python -m experiment.M3.bench_schedule --smoke-test        # CPU 随机小模型离线自检
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import statistics
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

from engine.batch import RequestState
from engine.config import EngineConfig
from engine.core import ModelCore
from engine.models import Qwen3ForCausalLM
from engine.scheduler import Scheduler

POLICIES: dict[str, dict] = {
    "naive": {"schedule": "naive"},
    "fixed1024": {"schedule": "fixed", "step_cap": 2048, "chunk_cap": 512, "prefill_budget": 1024},
    "fixed512": {"schedule": "fixed", "step_cap": 2048, "chunk_cap": 512, "prefill_budget": 512},
    "fixed256": {"schedule": "fixed", "step_cap": 2048, "chunk_cap": 512, "prefill_budget": 256},
    "fixed128": {"schedule": "fixed", "step_cap": 2048, "chunk_cap": 512, "prefill_budget": 128},
    "adaptive512": {
        "schedule": "adaptive", "step_cap": 2048, "chunk_cap": 512, "prefill_budget": 512,
        "itl_target": 0.05, "itl_window": 0.5, "itl_min_samples": 32,
    },
}
DEFAULT_POLICIES = ("naive", "fixed512", "fixed128", "adaptive512")

SUMMARY_FIELDS = (
    "max_gap_ms", "short_itl_p50_ms", "short_itl_p95_ms", "short_itl_p99_ms",
    "long_first_ms", "short_decode_tok_s", "peak_mib",
    "budget_final", "budget_updates", "prefill_chunks", "num_steps",
)


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = min(len(v) - 1, max(0, int(round(p / 100.0 * (len(v) - 1)))))
    return v[k]


def _sync(core: ModelCore) -> None:
    if core.device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def run_policy(
    core: ModelCore,
    short_prompts: list[list[int]],
    long_ids: list[int],
    policy_name: str,
    short_tokens: int = 32,
    inject_after: int = 4,
    queue_policy: str = "fifo",
) -> dict:
    """按指定调度策略跑一条固定轨迹，返回逐轮统计与逐步记录。"""
    if policy_name not in POLICIES:
        raise ValueError(f"未知策略: {policy_name}")
    config = dict(POLICIES[policy_name])
    sched_kwargs = {k: v for k, v in config.items() if k != "schedule"}
    sched = Scheduler(
        core, max_batch_size=8, max_model_len=4096, stop_token_ids=set(),
        schedule=config["schedule"], queue_policy=queue_policy, **sched_kwargs,
    )
    clock = time.perf_counter
    if core.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    start_time = clock()
    short_reqs = [
        sched.submit(f"short{i}", prompt, max_tokens=short_tokens)
        for i, prompt in enumerate(short_prompts)
    ]
    emit_times: dict[str, list[float]] = {r.req_id: [] for r in short_reqs}
    steps: list[dict] = []
    long_req = None
    submit_time = 0.0

    def do_step() -> object:
        nonlocal long_req
        tracked = [*short_reqs] + ([long_req] if long_req is not None else [])
        before = {r.req_id: len(r.out_ids) for r in tracked}
        _sync(core)
        t0 = clock()
        st = sched.step()
        _sync(core)
        t1 = clock()
        for req in tracked:
            new = len(req.out_ids) - before[req.req_id]
            if new:
                emit_times.setdefault(req.req_id, []).extend([t1] * new)
        steps.append({
            "duration_ms": (t1 - t0) * 1000.0,
            "prefill_tokens": st.prefill_tokens,
            "prefill_chunks": st.prefill_chunks,
            "decode_tokens": st.decode_tokens,
            "prefill_reqs": st.prefill,
            "decode_reqs": st.decode,
            "finished": st.finished,
            "queue": {
                "waiting": len(sched.waiting),
                "prefilling": len(sched.prefilling),
                "running": len(sched.running),
            },
            "budget": sched.prefill_budget,
            "reserved_pages": sum(sched.reserved.values()),
            "short_out": [len(r.out_ids) for r in short_reqs],
            "long_out": len(long_req.out_ids) if long_req is not None else 0,
        })
        return st

    # 阶段 1：短请求完成初始 prefill 并各自生成 inject_after 个 token
    guard = 4 * len(short_reqs) + short_tokens + 64
    while min(len(r.out_ids) for r in short_reqs) < inject_after:
        st = do_step()
        for req in short_reqs:
            if req.state is RequestState.ABORTED:
                raise RuntimeError(f"短请求 {req.req_id} 异常结束: {req.metrics.finish_reason}")
        if st.total == 0:
            raise RuntimeError("阶段 1 调度器无进展")
        if len(steps) > guard:
            raise RuntimeError("阶段 1 步数超限，请检查调度器状态")

    # 阶段 2：注入长请求，直到所有请求完成
    _sync(core)
    submit_time = clock()
    long_req = sched.submit("long", long_ids, max_tokens=1)
    emit_times["long"] = []
    max_steps = guard + 400
    while sched.waiting or sched.prefilling or sched.running:
        st = do_step()
        if st.total == 0 and not st.finished:
            raise RuntimeError("阶段 2 调度器无进展")
        if len(steps) > max_steps:
            raise RuntimeError("阶段 2 步数超限，请检查调度器状态")
    end_time = clock()

    for req in [*short_reqs, long_req]:
        if req.state is not RequestState.FINISHED:
            raise RuntimeError(
                f"请求 {req.req_id} 未正常结束: {req.state} {req.metrics.finish_reason}"
            )
    if core.num_free_pages != core.num_total_pages:
        raise RuntimeError(f"页泄漏: free={core.num_free_pages} total={core.num_total_pages}")

    # 干扰窗口：长请求提交之后的短请求 token 间隔
    itls_post: list[float] = []
    for req in short_reqs:
        times = emit_times[req.req_id]
        for a, b in zip(times, times[1:]):
            if b >= submit_time:
                itls_post.append(b - a)
    if not itls_post:
        raise RuntimeError("干扰窗口内没有短请求 ITL 样本")

    long_times = emit_times.get("long", [])
    if not long_times:
        raise RuntimeError("长请求没有生成 token")
    elapsed = max(1e-9, end_time - start_time)
    short_out_tokens = sum(len(r.out_ids) for r in short_reqs)

    return {
        "policy": policy_name,
        "config": config,
        "max_gap_ms": max(itls_post) * 1000.0,
        "short_itl_p50_ms": _pct(itls_post, 50) * 1000.0,
        "short_itl_p95_ms": _pct(itls_post, 95) * 1000.0,
        "short_itl_p99_ms": _pct(itls_post, 99) * 1000.0,
        "short_itl_samples": len(itls_post),
        "long_first_ms": (long_times[0] - submit_time) * 1000.0,
        "short_decode_tok_s": short_out_tokens / elapsed,
        "peak_mib": (torch.cuda.max_memory_allocated() / 2**20
                     if core.device.type == "cuda" else None),
        "budget_final": sched.prefill_budget,
        "budget_updates": sched.budget_updates,
        "prefill_chunks": sched.num_prefill_chunks,
        "prefill_tokens": sched.num_prefill_tokens,
        "num_steps": len(steps),
        "elapsed_s": elapsed,
        "free_pages": core.num_free_pages,
        "total_pages": core.num_total_pages,
        "short_ids": [list(r.out_ids) for r in short_reqs],
        "long_token": long_req.out_ids[0],
        "steps": steps,
    }


@torch.inference_mode()
def experiment(
    core: ModelCore,
    short_prompts: list[list[int]],
    long_ids: list[int],
    output: str | Path,
    rounds: int = 3,
    policy_names: list[str] | tuple[str, ...] | None = None,
    short_tokens: int = 32,
    inject_after: int = 4,
    queue_policy: str = "fifo",
) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    names = list(policy_names or DEFAULT_POLICIES)
    assert names, "至少选择一个策略"
    assert rounds >= 1
    assert 1 <= inject_after < short_tokens

    gpu = core.device.type == "cuda"
    info = dict(
        device=torch.cuda.get_device_name() if gpu else "cpu",
        cuda=torch.version.cuda, torch=str(torch.__version__),
        python=platform.python_version(), dtype=str(core.config.dtype),
        total_pages=core.num_total_pages, page_size=core.config.page_size,
        batch=len(short_prompts), input_lengths=[len(p) for p in short_prompts],
        long_length=len(long_ids), short_tokens=short_tokens, inject_after=inject_after,
        rounds=rounds, policies={name: POLICIES[name] for name in names},
        queue_policy=queue_policy,
        prefix_attention=core.config.prefix_attention,
        policy="engine scheduler only, greedy, fixed token budget, no EOS",
    )

    def save(name: str, data) -> None:
        (output / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")

    save("manifest.json", info)
    save("inputs.json", dict(short=short_prompts, long=long_ids))
    print(info, flush=True)

    warm_short = min(8, short_tokens)
    warm_inject = min(inject_after, max(1, warm_short - 1))
    print("开始预热，随后按轮换顺序执行", rounds * len(names), "组测量", flush=True)
    for name in names:
        run_policy(core, short_prompts, long_ids, name, warm_short, warm_inject,
                   queue_policy=queue_policy)
    assert core.num_free_pages == core.num_total_pages

    rows: list[dict] = []
    with (output / "runs.jsonl").open("w", encoding="utf8") as fp:
        for repeat in range(rounds):
            offset = repeat % len(names)
            order = names[offset:] + names[:offset]
            for name in order:
                row = run_policy(core, short_prompts, long_ids, name, short_tokens,
                                 inject_after, queue_policy=queue_policy)
                row["repeat"] = repeat
                fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                fp.flush()
                rows.append(row)
                print(f"run {repeat + 1} {name} max_gap_ms={row['max_gap_ms']:.2f} "
                      f"long_first_ms={row['long_first_ms']:.2f} "
                      f"budget={row['budget_final']} updates={row['budget_updates']}", flush=True)

    summary: dict = {}
    for name in names:
        group = [r for r in rows if r["policy"] == name]
        entry: dict = {}
        for key in SUMMARY_FIELDS:
            vals = [r[key] for r in group if r[key] is not None]
            if vals:
                entry[key] = round(statistics.median(vals), 3)
        summary[name] = entry
    summary["same_short_tokens"] = all(r["short_ids"] == rows[0]["short_ids"] for r in rows)
    summary["same_long_token"] = len({r["long_token"] for r in rows}) == 1
    summary["free_pages"] = core.num_free_pages
    summary["total_pages"] = core.num_total_pages
    save("summary.json", summary)

    check = dict(
        all_finished=all(r["free_pages"] == r["total_pages"] for r in rows),
        free_pages=core.num_free_pages,
        total_pages=core.num_total_pages,
        same_short_tokens=summary["same_short_tokens"],
        same_long_token=summary["same_long_token"],
        runs=len(rows),
        expected_runs=rounds * len(names),
        policy_names=names,
    )
    save("check.json", check)
    print("CHECK", check, flush=True)
    return summary


def run_gpu(
    model_path: str | None,
    path: str | Path,
    rounds: int,
    policy_names: list[str],
    short_tokens: int,
    inject_after: int,
    prefix_attention: str = "padded",
    queue_policy: str = "fifo",
) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("未检测到 CUDA，请使用魔搭 GPU 环境。仅验证流程可加 --smoke-test")
    print("GPU", torch.cuda.get_device_name(), "PyTorch", torch.__version__, flush=True)
    if model_path is None:
        from modelscope import snapshot_download

        print("正在加载 Qwen/Qwen3-0.6B，首次运行需要下载权重", flush=True)
        model_path = snapshot_download("Qwen/Qwen3-0.6B", allow_patterns=[
            "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
            "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json",
        ])
    cfg = Path(model_path) / "config.json"
    (Path(path) / "model_config.sha256").write_text(
        hashlib.sha256(cfg.read_bytes()).hexdigest(), encoding="utf8"
    )
    torch.manual_seed(17)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    core = ModelCore(EngineConfig(
        str(model_path), device="cuda", dtype=dtype, num_pages=64,
        prefix_attention=prefix_attention,
    ))

    def prompt(label: str, n: int) -> list[int]:
        sample = (
            "Example " + str(label) + ". A server reads a document and answers a question. "
            "Explain how an inference engine allocates and releases KV cache pages.\n"
        )
        ids = core.tokenizer.encode(sample, add_special_tokens=False)
        return (ids * (n // len(ids) + 1))[:n]

    return experiment(
        core, [prompt(i, 128) for i in range(4)], prompt(5, 2048), path,
        rounds, policy_names, short_tokens, inject_after, queue_policy=queue_policy,
    )


def smoke_test(
    path: str | Path,
    rounds: int,
    policy_names: list[str],
    short_tokens: int,
    inject_after: int,
    prefix_attention: str = "padded",
    queue_policy: str = "fifo",
) -> dict:
    """离线跑同样的调度、页账和结果写入流程，使用小型随机权重。"""
    from safetensors.torch import save_file

    print("CPU_SMOKE · 本地随机小模型，仅验证正确性和流程", flush=True)
    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.manual_seed(17)
    cfg = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
               num_attention_heads=4, num_key_value_heads=2, head_dim=8,
               vocab_size=64, max_position_embeddings=4096, rms_norm_eps=1e-6,
               tie_word_embeddings=False)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(cfg), encoding="utf8")
        save_file(Qwen3ForCausalLM(cfg).state_dict(), str(Path(tmp) / "model.safetensors"))
        core = ModelCore(EngineConfig(tmp, prefix_attention=prefix_attention))
    return experiment(
        core, [[i] * 128 for i in range(4)], [5] * 2048, path,
        rounds, policy_names, short_tokens, inject_after, queue_policy=queue_policy,
    )


def _fmt(value) -> str:
    return "-" if value is None else f"{value:.3f}"


def report(
    path: str | Path,
    summary: dict,
    rounds: int,
    policy_names: list[str],
    short_tokens: int,
    inject_after: int,
) -> bool:
    path = Path(path)
    check = json.loads((path / "check.json").read_text(encoding="utf8"))
    rows = [
        json.loads(line)
        for line in (path / "runs.jsonl").read_text(encoding="utf8").splitlines()
        if line.strip()
    ]
    if len(rows) != rounds * len(policy_names):
        raise RuntimeError("结果条数不完整")
    fields = [
        "policy", "max_gap_ms", "short_itl_p95_ms", "short_itl_p99_ms",
        "long_first_ms", "short_decode_tok_s", "peak_mib", "budget_final", "budget_updates",
    ]
    print("\nM3 调度对照（多轮中位数，引擎内固定轨迹）")
    print("  policy       最大停顿(ms)  ITL_P95(ms)  ITL_P99(ms)  长请求首token(ms)  短请求tok/s  峰值显存(MiB)  预算/更新")
    with (path / "summary.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for name in policy_names:
            r = summary[name]
            writer.writerow({"policy": name, **{k: r.get(k) for k in fields[1:]}})
            print(
                f"{name:>12} {r['max_gap_ms']:>12.3f} {r['short_itl_p95_ms']:>11.3f} "
                f"{r['short_itl_p99_ms']:>11.3f} {r['long_first_ms']:>17.3f} "
                f"{r['short_decode_tok_s']:>12.3f} {_fmt(r.get('peak_mib')):>14} "
                f"{r.get('budget_final', '-'):>5}/{r.get('budget_updates', '-')}"
            )
    ok = (
        check["all_finished"]
        and check["free_pages"] == check["total_pages"] == summary["free_pages"]
        and check["same_short_tokens"] and check["same_long_token"]
    )
    if ok:
        base = summary.get("naive")
        if base:
            for name in policy_names:
                if name == "naive":
                    continue
                r = summary[name]
                print(
                    f"相对 naive，{name} 最大停顿变化 "
                    f"{(r['max_gap_ms'] / base['max_gap_ms'] - 1):+.1%}，"
                    f"短请求 ITL P99 变化 "
                    f"{(r['short_itl_p99_ms'] / base['short_itl_p99_ms'] - 1):+.1%}，"
                    f"长请求首 token 时间变化 "
                    f"{(r['long_first_ms'] / base['long_first_ms'] - 1):+.1%}"
                )
    else:
        print("REVIEW_REQUIRED · 调度输出或页数不一致，请先检查 check.json 和 summary.json")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="M3 混合调度对照实验：naive / fixed / adaptive")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--model", help="使用本地 HF 权重目录，跳过下载")
    mode.add_argument("--smoke-test", action="store_true", help="CPU 随机小模型离线自检")
    ap.add_argument("--out", type=Path, help="保存结果的父目录，默认当前目录")
    ap.add_argument("--rounds", type=int, default=3, help="每个策略的测量次数，至少 3")
    ap.add_argument("--policies", default=",".join(DEFAULT_POLICIES),
                    help="逗号分隔策略: " + ", ".join(POLICIES))
    ap.add_argument("--short-tokens", type=int, default=32, help="短请求输出 token 数")
    ap.add_argument("--inject-after", type=int, default=4,
                    help="短请求各生成多少 token 后注入长请求")
    ap.add_argument("--prefix-attn", default="padded", choices=["padded", "split"],
                    help="分块 prefill 的前缀 attention 实现")
    ap.add_argument("--queue-policy", default="fifo", choices=["fifo", "shortest"],
                    help="等待队列策略：FIFO 或最短剩余输入优先")
    args = ap.parse_args()

    if args.rounds < 3:
        ap.error("--rounds 至少为 3")
    if not __debug__:
        ap.error("请移除 -O 参数，保留页回收等断言")
    names = [x.strip() for x in args.policies.split(",") if x.strip()]
    if not names:
        ap.error("--policies 不能为空")
    unknown = [n for n in names if n not in POLICIES]
    if unknown:
        ap.error(f"未知策略: {unknown}，可选: {list(POLICIES)}")
    if len(set(names)) != len(names):
        ap.error("--policies 不能重复")
    if args.inject_after < 1 or args.short_tokens <= args.inject_after:
        ap.error("需要 1 <= inject_after < short_tokens")

    label = "cpu_smoke" if args.smoke_test else "gpu"
    path = (args.out or Path.cwd()) / f"llmgo_m3_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    path.mkdir(parents=True, exist_ok=False)
    print("输出目录", path.resolve(), flush=True)

    try:
        versions: dict = {}
        for pkg in ("torch", "modelscope", "safetensors", "transformers"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = None
        versions.update(
            mode=label,
            model="random" if args.smoke_test else (
                "local" if args.model else "Qwen/Qwen3-0.6B"
            ),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            policies=names,
            short_tokens=args.short_tokens,
            inject_after=args.inject_after,
            prefix_attention=args.prefix_attn,
            queue_policy=args.queue_policy,
        )
        (path / "versions.json").write_text(
            json.dumps(versions, indent=2, ensure_ascii=False), encoding="utf8"
        )
        if args.smoke_test:
            summary = smoke_test(
                path, args.rounds, names, args.short_tokens, args.inject_after,
                args.prefix_attn, args.queue_policy,
            )
        else:
            summary = run_gpu(
                args.model, path, args.rounds, names, args.short_tokens, args.inject_after,
                args.prefix_attn, args.queue_policy,
            )
        ok = report(path, summary, args.rounds, names, args.short_tokens, args.inject_after)
    except (Exception, KeyboardInterrupt):
        (path / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        print("LLMGO_FAILED · 请查看诊断包中的 error.txt", flush=True)
        raise
    finally:
        archive = shutil.make_archive(str(path) + "_results", "zip", path)
        print("结果包", archive, flush=True)

    print("LLMGO_COMPLETE" if ok else "REVIEW_REQUIRED", label)


if __name__ == "__main__":
    main()
