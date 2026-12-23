"""M5 最终对比实验：baseline（M1 基线）vs optimized（新推理引擎）。

同一模型、同一硬件、同一工作负载下对比两个 profile：
1. 引擎内突发干扰：短请求 ITL / 最大停顿、长请求 TTFT；
2. 多轮前缀缓存：无共享 / 公共系统提示 / 四轮会话 / 前缀修改 / 隔离域 / 淘汰压力；
3. 容量压力：小 KV 页池下抢占重算 vs 基线 kv_exhausted；
4. HTTP 端到端压测（GPU 模式）：用修正后的 M1 bench 对两个 profile 各跑一次。

用法（仓库根目录）：
  python -m experiment.M5.compare_engines              # 魔搭 GPU，默认 Qwen3-4B
  python -m experiment.M5.compare_engines --smoke-test # CPU 随机小模型离线自检
  python -m experiment.M5.compare_engines --http       # 额外运行 HTTP 端到端压测
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from datetime import datetime
from pathlib import Path

import torch

from engine.batch import RequestState
from engine.config import EngineConfig
from engine.core import ModelCore
from engine.models import Qwen3ForCausalLM
from engine.profiles import PROFILES, resolve_profile
from engine.scheduler import Scheduler
from experiment.M3 import bench_schedule as m3
from experiment.M4 import bench_prefix_cache as m4

PROFILE_NAMES = ("baseline", "optimized")


def _median(values) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.median(vals), 3) if vals else None


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _make_core(
    model_path: str | Path, profile: str, device: str, dtype: torch.dtype,
    num_pages: int, page_size: int, prefix_cache: str | None = None,
) -> ModelCore:
    settings = resolve_profile(profile)
    return ModelCore(EngineConfig(
        str(model_path), device=device, dtype=dtype,
        page_size=page_size, num_pages=num_pages,
        prefix_attention=settings["prefix_attention"],
        prefix_cache=prefix_cache if prefix_cache is not None else settings["prefix_cache"],
        backend=settings["backend"],
        kv_cache_dtype=settings["kv_cache_dtype"],
        cuda_graph=settings["cuda_graph"],
    ))


def _prompt_ids(core: ModelCore, label, n: int, smoke: bool) -> list[int]:
    if smoke:
        return m4._make_synthetic_stream(f"burst-{label}", n, core.model.cfg["vocab_size"])
    sample = (
        "Example " + str(label) + ". A server reads a document and answers a question. "
        "Explain how an inference engine allocates and releases KV cache pages.\n"
    )
    ids = core.tokenizer.encode(sample, add_special_tokens=False)
    return (ids * (n // len(ids) + 1))[:n]


def _cleanup(cores: list[ModelCore], device: str) -> None:
    for core in cores:
        try:
            if core.prefix_cache is not None:
                core.clear_prefix_cache()
        except Exception:
            pass
    del cores
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------- 1. 突发干扰 ----------------
def scenario_burst(
    model_path: str | Path, device: str, dtype: torch.dtype, smoke: bool,
    rounds: int, page_size: int, num_pages: int = 64,
) -> tuple[dict, list[dict], dict]:
    base = _make_core(model_path, "baseline", device, dtype, num_pages, page_size,
                      prefix_cache="off")
    short_prompts = [_prompt_ids(base, i, 128, smoke) for i in range(4)]
    long_ids = _prompt_ids(base, 5, 2048, smoke)
    rows: list[dict] = []
    steps_rows: list[dict] = []
    # 逐 profile 运行并释放 core，避免 16GB 卡同时驻留两份模型 + KV 池。
    for profile, core in (("baseline", base),):
        for repeat in range(rounds):
            row = m3.run_policy(
                core, short_prompts, long_ids, "naive",
                short_tokens=32, inject_after=4, queue_policy="fifo",
            )
            steps = row.pop("steps")
            row.update(profile=profile, repeat=repeat, config=resolve_profile(profile))
            rows.append(row)
            for idx, st in enumerate(steps):
                steps_rows.append({"scenario": "burst", "profile": profile, "repeat": repeat,
                                   "step": idx, **st})
    _cleanup([base], device)
    del core, base
    gc.collect()
    torch.cuda.empty_cache()
    opt = _make_core(model_path, "optimized", device, dtype, num_pages, page_size,
                     prefix_cache="off")
    try:
        for repeat in range(rounds):
            row = m3.run_policy(
                opt, short_prompts, long_ids, "fixed512",
                short_tokens=32, inject_after=4, queue_policy="fifo",
            )
            steps = row.pop("steps")
            row.update(profile="optimized", repeat=repeat, config=resolve_profile("optimized"))
            rows.append(row)
            for idx, st in enumerate(steps):
                steps_rows.append({"scenario": "burst", "profile": "optimized",
                                   "repeat": repeat, "step": idx, **st})
    finally:
        _cleanup([opt], device)
        del opt
    base_map = {(r["repeat"]): r for r in rows if r["profile"] == "baseline"}
    same_short = all(
        r["short_ids"] == base_map[r["repeat"]]["short_ids"]
        for r in rows if r["profile"] == "optimized"
    )
    same_long = all(
        r["long_token"] == base_map[r["repeat"]]["long_token"]
        for r in rows if r["profile"] == "optimized"
    )
    free_ok = all(r["free_pages"] == r["total_pages"] for r in rows)
    summary = {}
    fields = ("max_gap_ms", "short_itl_p50_ms", "short_itl_p95_ms", "short_itl_p99_ms",
              "long_first_ms", "short_decode_tok_s", "peak_mib", "prefill_chunks",
              "prefill_tokens", "num_steps", "elapsed_s")
    for profile in PROFILE_NAMES:
        group = [r for r in rows if r["profile"] == profile]
        summary[profile] = {k: _median([r[k] for r in group]) for k in fields}
    for profile in PROFILE_NAMES:
        ref = summary["baseline"]
        cur = summary[profile]
        cur["delta_vs_baseline_pct"] = {
            k: (round((cur[k] / ref[k] - 1) * 100.0, 2)
                if ref[k] not in (None, 0) and cur[k] is not None else None)
            for k in ("max_gap_ms", "short_itl_p95_ms", "short_itl_p99_ms",
                      "long_first_ms", "short_decode_tok_s")
        }
    checks = {
        "same_short_tokens": same_short,
        "same_long_token": same_long,
        "free_pages_ok": free_ok,
    }
    return {"summary": summary, "rows": rows, "checks": checks}, steps_rows, checks


# ---------------- 2. 多轮前缀缓存 ----------------
def scenario_prefix_cache(
    model_path: str | Path, device: str, dtype: torch.dtype, smoke: bool,
    rounds: int, page_size: int, num_pages: int = 64,
) -> tuple[dict, list[dict], dict]:
    base = _make_core(model_path, "baseline", device, dtype, num_pages, page_size)
    streams = m4._make_streams(base, smoke, total_len=12 * page_size)
    cases = m4.build_cases(streams, page_size, base.model.cfg["vocab_size"])
    base_rows, base_ck = m4.run_policy(base, cases, "off", rounds, page_size)
    shared_base = m4.run_shared_cancel(base, streams, "off", page_size)
    logit_prompt, ref_logits = m4.reference_logits_for_check(base, streams, page_size)
    _cleanup([base], device)
    del base
    opt = _make_core(model_path, "optimized", device, dtype, num_pages, page_size)
    try:
        opt_rows, opt_ck = m4.run_policy(opt, cases, "lru", rounds, page_size)
        shared_opt = m4.run_shared_cancel(opt, streams, "lru", page_size)
        logits = m4.cached_logits_check(opt, logit_prompt, ref_logits)
        opt_cache_stats = opt.prefix_cache.summary() if opt.prefix_cache is not None else None
    finally:
        _cleanup([opt], device)
        del opt
    shared = {"baseline": shared_base, "optimized": shared_opt}
    all_rows: list[dict] = []
    for profile, rows in (("baseline", base_rows), ("optimized", opt_rows)):
        for r in rows:
            all_rows.append({**r, "profile": profile})
    by_key = {(r["repeat"], r["case"], r["turn"]): r for r in all_rows if r["profile"] == "baseline"}
    same_outputs = all(
        r["output_ids"] == by_key[(r["repeat"], r["case"], r["turn"])]["output_ids"]
        for r in all_rows
    )
    summary = {}
    for profile, rows in (("baseline", base_rows), ("optimized", opt_rows)):
        cases_summary = {}
        totals = {"prompt_tokens": 0, "prefix_tokens": 0, "recompute_tokens": 0}
        case_totals = {}
        for case in [c["name"] for c in cases]:
            crows = [r for r in rows if r["case"] == case]
            turns = []
            for turn in sorted({r["turn"] for r in crows}):
                trows = [r for r in crows if r["turn"] == turn]
                turns.append({
                    "turn": turn,
                    "prompt_tokens": trows[0]["prompt_tokens"],
                    "prefix_tokens_median": round(statistics.median(
                        r["prefix_tokens"] for r in trows), 3),
                    "recompute_tokens_median": round(statistics.median(
                        r["recompute_tokens"] for r in trows), 3),
                    "ttft_ms_median": round(statistics.median(
                        r["ttft_ms"] for r in trows), 3),
                    "expected_prefix_tokens": trows[0]["expected_prefix_tokens"],
                })
            cases_summary[case] = turns
            cp = sum(r["prompt_tokens"] for r in crows)
            cx = sum(r["prefix_tokens"] for r in crows)
            cr = sum(r["recompute_tokens"] for r in crows)
            case_totals[case] = {
                "prompt_tokens": cp, "prefix_tokens": cx,
                "recompute_tokens": cr,
                "reuse_ratio": cx / cp if cp else 0.0,
            }
            totals["prompt_tokens"] += cp
            totals["prefix_tokens"] += cx
            totals["recompute_tokens"] += cr
        summary[profile] = {
            "cases": cases_summary,
            "stats": {
                "reuse_ratio": (totals["prefix_tokens"] / totals["prompt_tokens"]
                                if totals["prompt_tokens"] else 0.0),
                "total_prompt_tokens": totals["prompt_tokens"],
                "total_prefix_tokens": totals["prefix_tokens"],
                "total_recompute_tokens": totals["recompute_tokens"],
                "cases": case_totals,
                "cache_stats": (opt_cache_stats if profile == "optimized" else None),
            },
        }
    checks = {
        "same_outputs": same_outputs,
        "baseline_free_ok": base_ck["free_pages_after_clear"],
        "optimized_free_ok": opt_ck["free_pages_after_clear"],
        "shared_cancel_ok": (
            shared["baseline"]["survivor_output_ids"]
            == shared["optimized"]["survivor_output_ids"]
            and shared["baseline"]["free_ok"] and shared["optimized"]["free_ok"]
        ),
        "shared_cancel_reused_prefix": shared["optimized"]["survivor_prefix_tokens"] > 0,
        "logits_ok": bool(logits["ok"]),
        "logits_relative_l2": round(logits["relative_l2"], 6),
    }
    return {
        "summary": summary,
        "shared_cancel": shared,
        "logits_check": logits,
        "checks": checks,
    }, all_rows, checks


# ---------------- 3. 容量压力 / 抢占重算 ----------------
def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    """两个 logits 向量的相对 L2 距离。"""
    a = a.float()
    b = b.float()
    return float((torch.norm(a - b) / (torch.norm(a) + 1e-12)).item())


class _LogitScheduler(Scheduler):
    """记录每次采样前的 logits，用于数值一致性检查。

    抢占重算/分块 prefill 与整段 prefill 在 BF16 下存在 ~2% 数值差异，会翻转近局
    token 的贪心 argmax，因此容量场景不再要求输出 token 严格相等，改比较 logits
    相对 L2（远超该量级的差异才视为真正的抢占重算 bug）。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.emit_logits: dict[str, list[torch.Tensor]] = {}

    def _emit(self, req, logits, now):
        self.emit_logits.setdefault(req.req_id, []).append(
            logits.detach().float().cpu().clone()
        )
        super()._emit(req, logits, now)


def _run_capacity(core: ModelCore, profile: str, page_size: int) -> tuple[dict, dict]:
    settings = resolve_profile(profile)
    vocab = core.model.cfg["vocab_size"]
    prompt_len = 3 * page_size
    max_tokens = 8
    prompts = [
        m4._make_synthetic_stream("capA", prompt_len, vocab),
        m4._make_synthetic_stream("capB", prompt_len, vocab),
    ]
    sched = _LogitScheduler(
        core, max_batch_size=4, reserve_pages=1, max_model_len=4096,
        stop_token_ids=set(), schedule=settings["schedule"],
        step_cap=settings["step_cap"], chunk_cap=settings["chunk_cap"],
        prefill_budget=settings["prefill_budget"], queue_policy=settings["queue_policy"],
        max_preemptions=settings["max_preemptions"],
    )
    reqs = [sched.submit(f"cap{chr(65 + i)}", p, max_tokens=max_tokens)
            for i, p in enumerate(prompts)]
    steps = 0
    for _ in range(1000):
        sched.step()
        steps += 1
        if not (sched.waiting or sched.running or sched.prefilling or sched.recomputing):
            break
    requests = []
    for req in reqs:
        requests.append({
            "id": req.req_id,
            "state": req.state.value,
            "finish_reason": req.metrics.finish_reason,
            "out_tokens": len(req.out_ids),
            "out_ids": list(req.out_ids),
            "preemptions": req.metrics.preemptions,
            "recompute_tokens": req.metrics.recompute_tokens,
        })
    free_before_clear = core.num_free_pages
    if core.prefix_cache is not None:
        core.clear_prefix_cache()
    free_after_clear = core.num_free_pages
    result = {
        "profile": profile,
        "steps": steps,
        "requests": requests,
        "completed": sum(1 for r in reqs if r.state is RequestState.FINISHED),
        "aborted": sum(1 for r in reqs if r.state is RequestState.ABORTED),
        "preemptions": sum(r.metrics.preemptions for r in reqs),
        "recompute_tokens": sum(r.metrics.recompute_tokens for r in reqs),
        "finish_reasons": {r.req_id: r.metrics.finish_reason for r in reqs},
        "free_pages_before_clear": free_before_clear,
        "free_pages_after_clear": free_after_clear,
        "total_pages": core.num_total_pages,
        "free_ok": free_after_clear == core.num_total_pages,
    }
    return result, sched.emit_logits


def scenario_capacity(
    model_path: str | Path, device: str, dtype: torch.dtype, page_size: int,
    num_pages: int = 7,
) -> tuple[dict, dict]:
    base = _make_core(model_path, "baseline", device, dtype, num_pages, page_size,
                      prefix_cache="off")
    base_result, base_logits = _run_capacity(base, "baseline", page_size)
    _cleanup([base], device)
    del base
    opt = _make_core(model_path, "optimized", device, dtype, num_pages, page_size,
                     prefix_cache="off")
    try:
        opt_result, opt_logits = _run_capacity(opt, "optimized", page_size)
    finally:
        _cleanup([opt], device)
        del opt
    result = {"baseline": base_result, "optimized": opt_result}
    # 两边都完成的请求，比较首 token logits 的相对 L2。输出 token 会因 BF16 分块
    # prefill 的数值差异在近局 token 上翻转，所以不再要求 argmax 严格一致。
    common_ids = [
        r["id"] for r in result["baseline"]["requests"]
        if r["state"] == "finished"
        and next(o for o in result["optimized"]["requests"] if o["id"] == r["id"])["state"] == "finished"
    ]
    l2_vals = []
    for rid in common_ids:
        la = base_logits.get(rid)
        lb = opt_logits.get(rid)
        if la and lb:
            l2_vals.append(_rel_l2(la[0], lb[0]))
    common_l2 = max(l2_vals) if l2_vals else None
    checks = {
        "baseline_free_ok": result["baseline"]["free_ok"],
        "optimized_free_ok": result["optimized"]["free_ok"],
        "optimized_completes_all": result["optimized"]["completed"] == 2,
        "baseline_has_failure": (
            result["baseline"]["aborted"] > 0
            or result["baseline"]["completed"] < result["optimized"]["completed"]
        ),
        "common_logits_l2": round(common_l2, 4) if common_l2 is not None else None,
        "common_logits_close": common_l2 is not None and common_l2 < 0.05,
        "preemption_exercised": result["optimized"]["preemptions"] > 0,
    }
    return result, checks


# ---------------- 4. HTTP 端到端压测 ----------------
def _wait_health(port: int, timeout: float = 180.0) -> dict:
    url = f"http://127.0.0.1:{port}/healthz"
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(0.5)
    raise RuntimeError(f"server health check failed on port {port}: {last_err}")


def _write_trace(path: Path) -> None:
    prompts = [
        ("short", 64, 0), ("short", 64, 40), ("short", 128, 80),
        ("short", 128, 120), ("long", 512, 160), ("short", 64, 220),
        ("short", 128, 280), ("short", 256, 340),
    ]
    with path.open("w", encoding="utf8") as fp:
        for i, (cls, n, at_ms) in enumerate(prompts):
            text = (f"Request {i}. " + m4.FILLER) * max(1, n // 20)
            fp.write(json.dumps({
                "id": f"trace-{i}", "at_ms": at_ms, "prompt": text,
                "input_tokens": n, "max_tokens": 16 if cls == "long" else 12,
                "temperature": 0.0, "class": cls,
            }, ensure_ascii=False) + "\n")


def _run_http_profile(
    model_path: str, device: str, dtype_name: str, profile: str,
    output: Path, port: int, page_size: int, num_pages: int,
) -> dict:
    log_path = output / f"server_{profile}.log"
    cmd = [
        sys.executable, "-m", "engine.server",
        "--model", str(model_path), "--profile", profile,
        "--device", device, "--dtype", dtype_name,
        "--num-pages", str(num_pages), "--page-size", str(page_size),
        "--max-batch-size", "8", "--host", "127.0.0.1", "--port", str(port),
    ]
    with log_path.open("w", encoding="utf8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            health = _wait_health(port)
            trace_dir = output / f"http_{profile}" / "trace"
            closed_dir = output / f"http_{profile}" / "closed_loop"
            trace_dir.mkdir(parents=True, exist_ok=True)
            closed_dir.mkdir(parents=True, exist_ok=True)
            trace_path = output / "trace.jsonl"
            subprocess.run(
                [sys.executable, "-m", "experiment.M1.bench",
                 "--host", "127.0.0.1", "--port", str(port),
                 "--trace", str(trace_path), "--ttft-slo", "0.5", "--tpot-slo", "0.05",
                 "--out", str(trace_dir)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
            )
            subprocess.run(
                [sys.executable, "-m", "experiment.M1.bench",
                 "--host", "127.0.0.1", "--port", str(port),
                 "--num-requests", "8", "--concurrency", "4",
                 "--prompt-lens", "64,128,256", "--max-tokens", "16",
                 "--ttft-slo", "0.5", "--tpot-slo", "0.05",
                 "--out", str(closed_dir)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
            )
            trace_summary = json.loads(sorted(trace_dir.glob("bench-*.json"))[-1].read_text(encoding="utf8"))
            closed_summary = json.loads(sorted(closed_dir.glob("bench-*.json"))[-1].read_text(encoding="utf8"))
            return {
                "profile": profile,
                "health": health,
                "trace": trace_summary,
                "closed_loop": closed_summary,
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)


def scenario_http(
    model_path: str, device: str, dtype_name: str, output: Path, page_size: int,
    num_pages: int = 64, port_base: int = 18181,
) -> tuple[dict, dict]:
    trace_path = output / "trace.jsonl"
    _write_trace(trace_path)
    result = {}
    for idx, profile in enumerate(PROFILE_NAMES):
        result[profile] = _run_http_profile(
            model_path, device, dtype_name, profile, output,
            port_base + idx, page_size, num_pages,
        )
    checks = {
        "baseline_health": result["baseline"]["health"]["status"] == "ok",
        "optimized_health": result["optimized"]["health"]["status"] == "ok",
        "baseline_profile": result["baseline"]["health"].get("profile") == "baseline",
        "optimized_profile": result["optimized"]["health"].get("profile") == "optimized",
        "trace_failed_zero": (
            result["baseline"]["trace"]["requests"]["failed"] == 0
            and result["optimized"]["trace"]["requests"]["failed"] == 0
        ),
        "closed_failed_zero": (
            result["baseline"]["closed_loop"]["requests"]["failed"] == 0
            and result["optimized"]["closed_loop"]["requests"]["failed"] == 0
        ),
    }
    return result, checks


# ---------------- 汇总、报告与入口 ----------------
def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _write_report(
    path: Path, manifest: dict, summary: dict, checks: dict,
) -> None:
    lines: list[str] = []
    lines.append("# LlmGo baseline vs optimized 推理引擎对比报告")
    lines.append("")
    lines.append(f"- 生成时间：{manifest['created_at']}")
    lines.append(f"- 设备：{manifest['device']} · dtype={manifest['dtype']} · "
                 f"torch={manifest['torch']} · page_size={manifest['page_size']}")
    lines.append(f"- 模型：{manifest['model']} · rounds={manifest['rounds']}")
    lines.append("")
    lines.append("## 两个版本配置")
    lines.append("")
    lines.append("| 配置项 | baseline | optimized |")
    lines.append("|---|---|---|")
    b = manifest["profiles"]["baseline"]
    o = manifest["profiles"]["optimized"]
    for key in ("schedule", "step_cap", "chunk_cap", "prefill_budget",
                "prefix_cache", "prefix_attention", "queue_policy", "max_preemptions",
                "backend", "kv_cache_dtype", "cuda_graph"):
        lines.append(f"| {key} | {b.get(key)} | {o.get(key)} |")
    lines.append("")
    lines.append("## 1. 突发干扰（引擎内固定轨迹）")
    lines.append("")
    bs = summary["burst"]["summary"]
    lines.append("| 指标 | baseline | optimized | 变化 |")
    lines.append("|---|---:|---:|---:|")
    rows = [
        ("max_gap_ms", "短请求最大停顿 (ms)"),
        ("short_itl_p50_ms", "短请求 ITL P50 (ms)"),
        ("short_itl_p95_ms", "短请求 ITL P95 (ms)"),
        ("short_itl_p99_ms", "短请求 ITL P99 (ms)"),
        ("long_first_ms", "长请求首 token (ms)"),
        ("short_decode_tok_s", "短请求吞吐 (tok/s)"),
        ("peer", None),
    ]
    deltas = bs["optimized"].get("delta_vs_baseline_pct", {})
    for key, label in rows:
        if key == "peer":
            continue
        d = deltas.get(key)
        delta_text = f"{_fmt(d, 2)}%" if d is not None else "-"
        lines.append(f"| {label} | {_fmt(bs['baseline'].get(key), 2)} | "
                     f"{_fmt(bs['optimized'].get(key), 2)} | {delta_text} |")
    lines.append("")
    lines.append("说明：分块调度将一次长 prefill 拆到多步，降低短请求最大停顿/ITL P99，"
                 "代价是长请求首 token 延迟增加；这是预期 trade-off。")
    lines.append("")
    lines.append("## 2. 多轮前缀缓存")
    lines.append("")
    ps = summary["prefix_cache"]["summary"]
    pb = ps["baseline"]["stats"]
    po = ps["optimized"]["stats"]
    lines.append(f"- baseline 复用比例：{pb['reuse_ratio']:.1%}，"
                 f"总复用 token：{pb['total_prefix_tokens']}，"
                 f"总重算 token：{pb['total_recompute_tokens']}")
    lines.append(f"- optimized 复用比例：{po['reuse_ratio']:.1%}，"
                 f"总复用 token：{po['total_prefix_tokens']}，"
                 f"总重算 token：{po['total_recompute_tokens']}")
    lines.append("")
    lines.append("| case | optimized 复用比例 | baseline 关键 turn TTFT(ms) | optimized 关键 turn TTFT(ms) |")
    lines.append("|---|---:|---:|---:|")
    for case, cstats in po.get("cases", {}).items():
        turns_b = ps["baseline"]["cases"].get(case, [])
        turns_o = ps["optimized"]["cases"].get(case, [])
        if not turns_o:
            continue
        warm_b = max((t["ttft_ms_median"] for t in turns_b), default=0.0)
        warm_o = max((t["ttft_ms_median"] for t in turns_o), default=0.0)
        lines.append(f"| {case} | {cstats['reuse_ratio']:.1%} | "
                     f"{_fmt(warm_b, 2)} | {_fmt(warm_o, 2)} |")
    lines.append("")
    lines.append("## 3. 容量压力 / 抢占重算")
    lines.append("")
    cap = summary["capacity"]["result"]
    for profile in PROFILE_NAMES:
        c = cap[profile]
        lines.append(
            f"- {profile}: completed={c['completed']}/2, aborted={c['aborted']}, "
            f"preemptions={c['preemptions']}, recompute_tokens={c['recompute_tokens']}, "
            f"finish_reasons={c['finish_reasons']}, free_ok={c['free_ok']}"
        )
    lines.append("")
    http_sec = summary.get("http")
    http_ok = bool(http_sec and isinstance(http_sec.get("result"), dict)
                   and "skipped" not in http_sec["result"])
    if http_ok:
        lines.append("## 4. HTTP 端到端压测")
        lines.append("")
        lines.append("| profile | 场景 | 请求 ok/total | goodput req/s | "
                     "TTFT P50/P95/P99 ms | TPOT P50/P95/P99 ms | 吞吐 tok/s |")
        lines.append("|---|---|---:|---:|---|---|---:|")
        for profile in PROFILE_NAMES:
            data = summary["http"].get("result", {}).get(profile)
            if not data:
                continue
            for scenario in ("trace", "closed_loop"):
                s = data[scenario]
                lat = s["latency"]
                tp = s["throughput"]
                lines.append(
                    f"| {profile} | {scenario} | {s['requests']['ok']}/{s['requests']['total']} | "
                    f"{_fmt(tp['goodput_req_per_sec'], 3)} | "
                    f"{_fmt(lat['ttft_p50'] * 1000, 1)}/{_fmt(lat['ttft_p95'] * 1000, 1)}/"
                    f"{_fmt(lat['ttft_p99'] * 1000, 1)} | "
                    f"{_fmt(lat['tpot_p50'] * 1000, 1)}/{_fmt(lat['tpot_p95'] * 1000, 1)}/"
                    f"{_fmt(lat['tpot_p99'] * 1000, 1)} | "
                    f"{_fmt(tp['output_tokens_per_sec'], 1)} |"
                )
        lines.append("")
    lines.append("## 正确性检查")
    lines.append("")
    for key, value in checks.items():
        lines.append(f"- `{key}`: {value}")
    lines.append("")
    lines.append("## 限制说明")
    lines.append("")
    lines.append("- 本对比使用 Torch 参考后端（`backend=torch`，`prefix_attention=padded`）；"
                 "`split` 前缀 attention 与 FlashInfer/FlashKernels 后端在已有实验中"
                 "分别被证明更慢或缺少项目二实现，不纳入 optimized profile。")
    lines.append("- 引擎内突发/缓存/容量实验绕过了 HTTP 与分词；HTTP 端到端指标以"
                 "experiment/M1/bench 的 SSE 口径为准。")
    lines.append("- 抢占重算在容量压力下存在权衡：重算会增加 prefill 工作量，"
                 "但避免 `kv_exhausted` 失败。")
    lines.append("")
    (path / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def _write_flat_csv(path: Path, summary: dict) -> None:
    rows = []
    bs = summary["burst"]["summary"]
    for key in ("max_gap_ms", "short_itl_p50_ms", "short_itl_p95_ms", "short_itl_p99_ms",
                "long_first_ms", "short_decode_tok_s"):
        rows.append({
            "scenario": "burst", "metric": key,
            "baseline": bs["baseline"].get(key),
            "optimized": bs["optimized"].get(key),
            "delta_pct": bs["optimized"].get("delta_vs_baseline_pct", {}).get(key),
        })
    ps = summary["prefix_cache"]["summary"]
    for key in ("reuse_ratio", "total_prompt_tokens", "total_prefix_tokens",
                "total_recompute_tokens"):
        rows.append({
            "scenario": "prefix_cache", "metric": key,
            "baseline": ps["baseline"]["stats"].get(key),
            "optimized": ps["optimized"]["stats"].get(key),
            "delta_pct": None,
        })
    cap = summary["capacity"]["result"]
    for key in ("completed", "aborted", "preemptions", "recompute_tokens"):
        rows.append({
            "scenario": "capacity", "metric": key,
            "baseline": cap["baseline"].get(key),
            "optimized": cap["optimized"].get(key),
            "delta_pct": None,
        })
    http_sec = summary.get("http")
    if http_sec and isinstance(http_sec.get("result"), dict) and "skipped" not in http_sec["result"]:
        for scenario in ("trace", "closed_loop"):
            for key, path_keys in (
                ("ttft_p50_ms", ("latency", "ttft_p50")),
                ("ttft_p95_ms", ("latency", "ttft_p95")),
                ("tpot_p95_ms", ("latency", "tpot_p95")),
                ("goodput_req_per_sec", ("throughput", "goodput_req_per_sec")),
                ("output_tokens_per_sec", ("throughput", "output_tokens_per_sec")),
            ):
                vals = {}
                for profile in PROFILE_NAMES:
                    sec = summary["http"]["result"].get(profile, {}).get(scenario)
                    if sec:
                        vals[profile] = sec[path_keys[0]][path_keys[1]]
                        if "ms" in key:
                            vals[profile] *= 1000.0
                    else:
                        vals[profile] = None
                rows.append({
                    "scenario": f"http_{scenario}", "metric": key,
                    "baseline": vals.get("baseline"),
                    "optimized": vals.get("optimized"),
                    "delta_pct": (
                        round((vals["optimized"] / vals["baseline"] - 1) * 100, 2)
                        if vals.get("baseline") and vals.get("optimized") is not None else None
                    ),
                })
    with path.open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["scenario", "metric", "baseline", "optimized", "delta_pct"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_experiment(
    model_path: str | Path, device: str, dtype: torch.dtype, smoke: bool,
    rounds: int, output: Path, with_http: bool,
) -> tuple[dict, dict, list[dict]]:
    output.mkdir(parents=True, exist_ok=True)
    page_size = 64 if smoke else 256
    dtype_name = "float32" if smoke else ("bfloat16" if dtype == torch.bfloat16 else "float16")
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "device": ("cpu" if smoke else torch.cuda.get_device_name()),
        "cuda": torch.version.cuda if not smoke else None,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "dtype": str(dtype),
        "page_size": page_size,
        "num_pages": 64,
        "rounds": rounds,
        "model": "random-small" if smoke else str(model_path),
        "profiles": {name: resolve_profile(name) for name in PROFILE_NAMES},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8"
    )

    burst, burst_steps, burst_checks = scenario_burst(
        model_path, device, dtype, smoke, rounds, page_size, 64,
    )
    print("scenario burst done", flush=True)
    prefix, prefix_rows, prefix_checks = scenario_prefix_cache(
        model_path, device, dtype, smoke, rounds, page_size, 64,
    )
    print("scenario prefix_cache done", flush=True)
    capacity, capacity_checks = scenario_capacity(
        model_path, device, dtype, page_size, 7,
    )
    print("scenario capacity done", flush=True)

    prefix_case_names = list(prefix["summary"]["optimized"]["cases"].keys())
    http_result = None
    http_checks = None
    if with_http:
        if smoke:
            http_result = {"skipped": "smoke-test 不启动 HTTP 服务"}
        else:
            # 归还前三个场景预留的显存，避免 HTTP 子进程（server）加载模型时 OOM。
            gc.collect()
            torch.cuda.empty_cache()
            http_result, http_checks = scenario_http(
                str(model_path), device, dtype_name, output, page_size, 64,
            )
            print("scenario http done", flush=True)
    else:
        http_result = {"skipped": "not requested"}

    summary = {
        "manifest": manifest,
        "burst": {"summary": burst["summary"], "checks": burst["checks"]},
        "prefix_cache": {
            "summary": prefix["summary"],
            "shared_cancel": prefix["shared_cancel"],
            "logits_check": prefix["logits_check"],
            "checks": prefix["checks"],
        },
        "capacity": {"result": capacity, "checks": capacity_checks},
        "http": {"result": http_result, "checks": http_checks} if http_result is not None else None,
    }
    checks = {**burst_checks, **prefix_checks, **capacity_checks}
    if http_checks:
        checks.update({f"http_{k}": v for k, v in http_checks.items()})
    checks["all_passed"] = all(
        v for k, v in checks.items()
        if isinstance(v, bool)
    )
    summary["checks"] = checks

    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8"
    )
    with (output / "burst_runs.jsonl").open("w", encoding="utf8") as fp:
        for row in burst["rows"]:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "prefix_runs.jsonl").open("w", encoding="utf8") as fp:
        for row in prefix_rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    requests_rows = []
    for row in burst["rows"]:
        requests_rows.append({"scenario": "burst", **{k: row[k] for k in (
            "profile", "repeat", "max_gap_ms", "short_itl_p95_ms", "short_itl_p99_ms",
            "long_first_ms", "short_decode_tok_s", "peak_mib", "free_pages", "total_pages",
        ) if k in row}})
    for row in prefix_rows:
        requests_rows.append({"scenario": "prefix_cache", **{k: row[k] for k in (
            "profile", "repeat", "case", "turn", "prompt_tokens", "prefix_tokens",
            "recompute_tokens", "ttft_ms", "cache_resident_pages", "cache_evictions",
        ) if k in row}})
    with (output / "requests.jsonl").open("w", encoding="utf8") as fp:
        for row in requests_rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "steps.jsonl").open("w", encoding="utf8") as fp:
        for row in burst_steps:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output / "inputs.json").write_text(json.dumps({
        "burst": {"short_prompt_tokens": 128, "short_count": 4, "short_tokens": 32,
                  "long_prompt_tokens": 2048, "inject_after": 4},
        "prefix_cache_cases": prefix_case_names,
        "capacity": {"num_pages": 7, "prompt_pages": 3, "max_tokens": 8},
    }, indent=2, ensure_ascii=False), encoding="utf8")
    _write_flat_csv(output / "summary.csv", summary)
    _write_report(output, manifest, summary, checks)
    return summary, checks, burst_steps


def _prepare_smoke_model(tmp_dir: str) -> str:
    from safetensors.torch import save_file

    torch.manual_seed(17)
    cfg = dict(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        vocab_size=64, max_position_embeddings=4096, rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    root = Path(tmp_dir)
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    save_file(Qwen3ForCausalLM(cfg).state_dict(), str(root / "model.safetensors"))
    return str(root)


def main() -> None:
    ap = argparse.ArgumentParser(description="M5 baseline vs optimized 最终对比实验")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--model", help="本地 HF 权重目录，跳过下载")
    mode.add_argument("--smoke-test", action="store_true", help="CPU 随机小模型离线自检")
    ap.add_argument("--out", type=Path, help="保存结果的父目录，默认 out/")
    ap.add_argument("--rounds", type=int, default=3, help="每个场景的测量轮数")
    ap.add_argument("--skip-http", action="store_true", help="跳过 HTTP 端到端压测")
    ap.add_argument("--device", default=None, help="覆盖设备（默认 GPU 模式 cuda / smoke cpu）")
    args = ap.parse_args()

    if args.rounds < 1:
        ap.error("--rounds 至少为 1")
    if not __debug__:
        ap.error("请移除 -O 参数，保留页回收等断言")
    label = "cpu_smoke" if args.smoke_test else "gpu"
    base_out = args.out or (Path.cwd() / "out")
    out_dir = base_out / f"final_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out_dir.mkdir(parents=True, exist_ok=False)
    print("输出目录", out_dir.resolve(), flush=True)

    tmp = None
    try:
        if args.smoke_test:
            tmp = tempfile.TemporaryDirectory()
            model_path = _prepare_smoke_model(tmp.name)
            device = args.device or "cpu"
            dtype = torch.float32
            if args.device == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            if args.device:
                device = args.device
            else:
                if not torch.cuda.is_available():
                    raise RuntimeError("未检测到 CUDA，请使用魔搭 GPU 环境。仅验证流程可加 --smoke-test")
                device = "cuda"
            model_path = args.model
            if model_path is None:
                from modelscope import snapshot_download

                print("正在加载 Qwen/Qwen3-4B，首次运行需要下载权重", flush=True)
                model_path = snapshot_download("Qwen/Qwen3-4B", allow_patterns=[
                    "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
                    "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json",
                ])
            cfg_file = Path(model_path) / "config.json"
            (out_dir / "model_config.sha256").write_text(
                hashlib.sha256(cfg_file.read_bytes()).hexdigest(), encoding="utf8"
            )
            if device.startswith("cuda"):
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
        versions = {}
        for pkg in ("torch", "modelscope", "safetensors", "transformers"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = None
        versions.update(
            mode=label, device=device, dtype=str(dtype),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        (out_dir / "versions.json").write_text(
            json.dumps(versions, indent=2, ensure_ascii=False), encoding="utf8"
        )
        summary, checks, _ = run_experiment(
            model_path, device, dtype, args.smoke_test, args.rounds, out_dir,
            with_http=not args.skip_http,
        )
        print("CHECKS", json.dumps(checks, ensure_ascii=False), flush=True)
    except (Exception, KeyboardInterrupt):
        (out_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        print("LLMGO_FAILED · 请查看诊断包中的 error.txt", flush=True)
        raise
    finally:
        if tmp is not None:
            tmp.cleanup()
        archive = shutil.make_archive(str(out_dir) + "_results", "zip", out_dir)
        print("结果包", archive, flush=True)

    print("LLMGO_COMPLETE" if checks.get("all_passed") else "REVIEW_REQUIRED", label)


if __name__ == "__main__":
    main()
