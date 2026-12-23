"""M4 多轮前缀缓存实验：无共享、公共系统提示、4 轮会话、前缀修改、隔离域。

在引擎内用真实 ModelCore + Scheduler 顺序请求，对比 off / lru / fifo / cost：
冷启动与热复用 TTFT、复用 token 占比、实际重算 token、缓存驻留页与淘汰数。
不经过 HTTP 与分词；每个 case 开始前清空缓存，scheduler 用 naive 单请求模式隔离调度影响。

用法（仓库根目录）：
  python -m experiment.M4.bench_prefix_cache                 # 魔搭 GPU，默认 Qwen3-4B
  python -m experiment.M4.bench_prefix_cache --model models/Qwen3-4B
  python -m experiment.M4.bench_prefix_cache --smoke-test    # CPU 随机小模型离线自检
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import math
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

FILLER = (
    "A server reads a document and answers a question. "
    "Explain how an inference engine allocates and releases KV cache pages. "
)


def _make_synthetic_stream(name: str, total_len: int, vocab: int) -> list[int]:
    seed = 1000 + sum((i + 1) * ord(c) for i, c in enumerate(name))
    g = torch.Generator().manual_seed(seed)
    vals = torch.randint(1, max(2, vocab), (total_len,), generator=g).tolist()
    # 保证不同 stream 的第一页不同，避免无共享用例意外命中
    vals[0] = 1 + (seed % max(1, vocab - 1))
    if total_len > 1:
        vals[1] = 1 + ((seed // 7) % max(1, vocab - 1))
    return vals


def _make_streams(core: ModelCore, smoke: bool, total_len: int) -> dict[str, list[int]]:
    vocab = core.model.cfg["vocab_size"]
    names = [
        "sys", "noA", "noB", "tailA", "tailB", "sec0", "sec1", "sec2", "sec3",
        "segA", "segB", "domain", *[f"p{i}" for i in range(24)],
    ]
    streams: dict[str, list[int]] = {}
    tokenizer = None
    if not smoke:
        try:
            tokenizer = core.tokenizer
        except Exception:
            tokenizer = None
    for name in names:
        if tokenizer is not None:
            text = f"Section {name}. " + FILLER
            ids = tokenizer.encode(text, add_special_tokens=False)
            if not ids:
                ids = [1]
            if len(ids) < total_len:
                ids = (ids * (total_len // len(ids) + 1))[:total_len]
            else:
                ids = ids[:total_len]
            # 不同名字用不同的 token 前缀，避免 page0 意外相同
            tag = tokenizer.encode(f"{name} ", add_special_tokens=False)
            ids = (tag + ids)[:total_len]
            streams[name] = ids
        else:
            streams[name] = _make_synthetic_stream(name, total_len, vocab)
    return streams


def _seg(stream: list[int], n: int) -> list[int]:
    return stream[:n]


def build_cases(streams: dict[str, list[int]], page_size: int, vocab: int) -> list[dict]:
    P = page_size
    sys = _seg(streams["sys"], 3 * P)
    cases: list[dict] = []

    cases.append({
        "name": "no_sharing",
        "requests": [
            {"prompt": _seg(streams["noA"], 4 * P), "domain": "default", "expected": 0},
            {"prompt": _seg(streams["noB"], 4 * P), "domain": "default", "expected": 0},
        ],
    })

    common = [sys + _seg(streams["tailA"], P), sys + _seg(streams["tailB"], P)]
    cases.append({
        "name": "common_system",
        "requests": [
            {"prompt": common[0], "domain": "default", "expected": 0},
            {"prompt": common[1], "domain": "default", "expected": 3 * P},
        ],
    })

    four_turn = []
    acc: list[int] = []
    expected = [0]
    for t in range(4):
        acc += _seg(streams[f"sec{t}"], P)
        four_turn.append({
            "prompt": sys + acc, "domain": "default",
            "expected": 0 if t == 0 else (3 + t) * P,
        })
        expected.append((3 + t) * P)
    cases.append({"name": "four_turn", "requests": four_turn})

    p1 = sys + _seg(streams["segA"], P) + _seg(streams["segB"], P)
    p2 = list(p1)
    idx = P + 1
    old = p2[idx]
    p2[idx] = (old + 1) % max(2, vocab)
    if p2[idx] == old:
        p2[idx] = (old + 2) % max(2, vocab)
    cases.append({
        "name": "prefix_modified",
        "requests": [
            {"prompt": p1, "domain": "default", "expected": 0},
            {"prompt": p2, "domain": "default", "expected": P},
        ],
    })

    dom_prompt = sys + _seg(streams["domain"], P)
    cases.append({
        "name": "domain_isolation",
        "requests": [
            {"prompt": dom_prompt, "domain": "tenant-a", "expected": 0},
            {"prompt": dom_prompt, "domain": "tenant-b", "expected": 0},
            {"prompt": dom_prompt, "domain": "tenant-a", "expected": 3 * P},
        ],
    })

    # 容量压力：24 条请求超过 64 页容量；每 3 条中 2 条共享 3P 系统提示、1 条为 7P
    # 独立长输入（不 pin 系统页），使 FIFO 容易淘汰最老的系统页，而 LRU/cost 因
    # 最近使用/高命中更可能保留。命中数依赖策略，不设固定 expected。
    pressure = []
    for i in range(24):
        tail = _seg(streams[f"p{i}"], 4 * P)
        if i % 3 == 2:
            prompt = _seg(streams[f"p{i}"], 7 * P)
        else:
            prompt = sys + tail
        pressure.append({
            "prompt": prompt, "domain": "pressure",
            "expected": 0 if i == 0 else None,
        })
    cases.append({"name": "eviction_pressure", "requests": pressure})

    # cost vs LRU：前缀 A 多次命中（hits 高但不再新鲜），前缀 B 只出现过一次；
    # 再用大量唯一长输入制造淘汰压力，随后分别查询 A / B 看哪个策略保留了什么。
    shared_a = _seg(streams["segA"], 4 * P)
    shared_b = _seg(streams["segB"], 4 * P)
    cvl_requests = []
    for i in range(4):
        tail = _seg(streams[f"p{i}"], P)
        cvl_requests.append({
            "prompt": shared_a + tail, "domain": "cvl",
            "expected": 0 if i == 0 else 4 * P,
        })
    cvl_requests.append({
        "prompt": shared_b + _seg(streams["p10"], P), "domain": "cvl", "expected": 0,
    })
    for i in range(12):
        prompt = _seg(streams[f"p{i}"], 5 * P)
        cvl_requests.append({"prompt": prompt, "domain": "cvl", "expected": 0})
    cvl_requests.append({
        "prompt": shared_a + _seg(streams["p20"], P), "domain": "cvl", "expected": None,
    })
    cvl_requests.append({
        "prompt": shared_b + _seg(streams["p21"], P), "domain": "cvl", "expected": None,
    })
    cases.append({"name": "cost_vs_lru", "requests": cvl_requests})
    return cases


def run_request(core: ModelCore, prompt: list[int], domain: str, max_tokens: int = 2) -> dict:
    sched = Scheduler(
        core, max_batch_size=1, reserve_pages=0, max_model_len=max(4096, len(prompt) + max_tokens),
        stop_token_ids=set(), schedule="naive",
    )
    req = sched.submit("r", prompt, max_tokens=max_tokens, domain=domain)
    for _ in range(10000):
        st = sched.step()
        if req.state.value == "finished":
            break
        if st.total == 0 and not sched.waiting and not sched.running and not sched.prefilling:
            raise RuntimeError(f"请求未完成: {req.state} {req.metrics.finish_reason}")
    else:
        raise RuntimeError("请求步数超限")
    if req.state.value != "finished":
        raise RuntimeError(f"请求异常结束: {req.state} {req.metrics.finish_reason}")
    cache = core.prefix_cache
    return {
        "ttft_ms": req.metrics.ttft * 1000.0,
        "prefix_tokens": req.metrics.prefix_tokens,
        "recompute_tokens": len(prompt) - req.metrics.prefix_tokens,
        "prompt_tokens": len(prompt),
        "output_ids": list(req.out_ids),
        "cache_resident_pages": cache.resident_pages if cache is not None else 0,
        "cache_evictable_pages": cache.evictable_pages if cache is not None else 0,
        "cache_evictions": cache.stats["evictions"] if cache is not None else 0,
    }


def run_policy(
    core: ModelCore, cases: list[dict], policy: str, rounds: int, page_size: int
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    free_ok = True
    for repeat in range(rounds):
        for case in cases:
            if core.prefix_cache is not None:
                core.clear_prefix_cache()
            for turn, req in enumerate(case["requests"]):
                row = run_request(core, req["prompt"], req["domain"])
                expected = 0 if policy == "off" else req["expected"]
                max_reuse = ((len(req["prompt"]) - 1) // page_size) * page_size
                hit_ok = True if expected is None else (row["prefix_tokens"] == expected)
                row.update(
                    policy=policy, repeat=repeat, case=case["name"], turn=turn,
                    expected_prefix_tokens=expected,
                    max_reusable_tokens=max_reuse,
                    hit_expected=hit_ok,
                    within_max_reuse=(row["prefix_tokens"] <= max_reuse),
                    domain=req["domain"],
                )
                rows.append(row)
            if core.prefix_cache is not None:
                core.clear_prefix_cache()
            if core.num_free_pages != core.num_total_pages:
                free_ok = False
    check = {
        "free_pages_after_clear": free_ok,
        "free_pages": core.num_free_pages,
        "total_pages": core.num_total_pages,
    }
    return rows, check


def run_shared_cancel(
    core: ModelCore, streams: dict[str, list[int]], policy: str, page_size: int,
    max_tokens: int = 3,
) -> dict:
    """共享前缀的两个并发请求中取消一个，验证另一个输出与页账不受影响。"""
    P = page_size
    if core.prefix_cache is not None:
        core.clear_prefix_cache()
    base_prompt = _seg(streams["sys"], 3 * P) + _seg(streams["segA"], P)
    warm_prompt = base_prompt + _seg(streams["p20"], P)
    sched_kwargs = dict(
        max_batch_size=2, max_model_len=4096, stop_token_ids=set(), schedule="fixed",
        step_cap=2048, chunk_cap=512, prefill_budget=512,
    )
    warm_sched = Scheduler(core, **sched_kwargs)
    warm_sched.submit("warm", warm_prompt, max_tokens=1, domain="cancel")
    for _ in range(200):
        warm_sched.step()
        if not (warm_sched.waiting or warm_sched.running or warm_sched.prefilling
                or warm_sched.recomputing):
            break

    qa = base_prompt + _seg(streams["p21"], P)
    qb = base_prompt + _seg(streams["p22"], P)
    sched = Scheduler(core, **sched_kwargs)
    ra = sched.submit("cancel-a", qa, max_tokens=max_tokens, domain="cancel")
    rb = sched.submit("cancel-b", qb, max_tokens=max_tokens, domain="cancel")
    for _ in range(400):
        if len(ra.out_ids) >= 1 and ra.state not in (RequestState.FINISHED, RequestState.ABORTED):
            sched.cancel(ra.req_id)
        sched.step()
        if not (sched.waiting or sched.running or sched.prefilling or sched.recomputing):
            break
    result = {
        "policy": policy,
        "cancelled_reason": ra.metrics.finish_reason,
        "cancelled_prefix_tokens": ra.metrics.prefix_tokens,
        "survivor_prefix_tokens": rb.metrics.prefix_tokens,
        "survivor_output_ids": list(rb.out_ids),
        "survivor_finished": rb.state is RequestState.FINISHED,
        "free_pages": core.num_free_pages,
        "total_pages": core.num_total_pages,
    }
    if core.prefix_cache is not None:
        core.clear_prefix_cache()
    result["free_pages_after_clear"] = core.num_free_pages
    result["free_ok"] = core.num_free_pages == core.num_total_pages
    return result


@torch.inference_mode()
def reference_logits_for_check(
    off_core: ModelCore, streams: dict[str, list[int]], page_size: int,
) -> tuple[list[int], torch.Tensor]:
    """无缓存全量 prefill 的参考末位置 logits（可先算完释放未缓存 core）。"""
    P = page_size
    prompt = _seg(streams["sys"], 3 * P) + _seg(streams["segA"], P) + _seg(streams["segB"], P)
    if off_core.prefix_cache is not None:
        off_core.clear_prefix_cache()
    seq_ref = off_core.new_seq()
    ref = off_core.prefill(seq_ref, prompt, domain="logit-check")
    seq_ref.release()
    return prompt, ref.detach().clone()


@torch.inference_mode()
def cached_logits_check(
    cache_core: ModelCore, prompt: list[int], ref: torch.Tensor,
) -> dict:
    """缓存命中与参考 logits 对齐检查。"""
    if cache_core.prefix_cache is not None:
        cache_core.clear_prefix_cache()
    warm = cache_core.new_seq()
    cache_core.prefill(warm, prompt, domain="logit-check")
    warm.release()
    seq = cache_core.new_seq()
    matched = cache_core.attach_prefix(seq, prompt, domain="logit-check")
    got = cache_core.prefill(seq, prompt[matched:], domain="logit-check")
    seq.release()
    if cache_core.prefix_cache is not None:
        cache_core.clear_prefix_cache()
    diff = (got.float() - ref.float()).abs()
    rel_l2 = float(diff.norm() / ref.float().norm().clamp_min(1e-7))
    return {
        "matched_tokens": matched,
        "max_abs": float(diff.max()),
        "relative_l2": rel_l2,
        "top1_match": int(got.argmax()) == int(ref.argmax()),
        "ok": bool(float(diff.max()) < float("inf") and rel_l2 <= 0.05
                   and int(got.argmax()) == int(ref.argmax())),
        "free_pages": cache_core.num_free_pages,
        "total_pages": cache_core.num_total_pages,
    }


def logits_alignment_check(
    off_core: ModelCore, cache_core: ModelCore, streams: dict[str, list[int]],
    page_size: int,
) -> dict:
    """缓存命中与无缓存全量 prefill 的末位置 logits 对齐检查。"""
    prompt, ref = reference_logits_for_check(off_core, streams, page_size)
    return cached_logits_check(cache_core, prompt, ref)


def _release_core(core: ModelCore) -> None:
    """释放 GPU 上的 model/KV 池，避免 16GB 卡同时驻留多个模型。"""
    try:
        if core.prefix_cache is not None:
            core.clear_prefix_cache()
    except Exception:
        pass
    del core
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def experiment(
    make_core,
    path: str | Path,
    rounds: int,
    policies: list[str],
    page_size: int,
    smoke: bool,
) -> tuple[dict, dict]:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    policy_names = ["off"] + [p for p in policies if p != "off"]
    for p in policy_names:
        if p not in ("off", "lru", "fifo", "cost"):
            raise ValueError(f"未知策略: {p}")

    def save(name: str, data) -> None:
        (path / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")

    first_core = make_core("off")
    cfg = first_core.model.cfg
    streams = _make_streams(first_core, smoke, total_len=12 * page_size)
    cases = build_cases(streams, page_size, cfg["vocab_size"])
    save("inputs.json", {
        "cases": [
            {"name": c["name"], "requests": [
                {"prompt_len": len(r["prompt"]), "domain": r["domain"],
                 "expected_prefix_tokens": r["expected"]}
                for r in c["requests"]
            ]} for c in cases
        ],
        "streams": streams,
    })

    all_rows: list[dict] = []
    checks: dict[str, dict] = {}
    shared_cancel: dict[str, dict] = {}
    logits_check: dict[str, dict] = {}
    cache_stats_by_policy: dict[str, dict | None] = {}
    # 逐个策略创建/释放 core：Qwen3-4B 在 16GB 卡上不能同时驻留多个模型。
    rows, ck = run_policy(first_core, cases, "off", rounds, page_size)
    all_rows.extend(rows)
    checks["off"] = ck
    print(f"policy=off: {len(rows)} runs, free_ok={ck['free_pages_after_clear']}", flush=True)
    shared_cancel["off"] = run_shared_cancel(first_core, streams, "off", page_size)
    logit_prompt, ref_logits = reference_logits_for_check(first_core, streams, page_size)
    cache_stats_by_policy["off"] = None
    _release_core(first_core)
    del first_core
    for p in policy_names[1:]:
        core = make_core(p)
        rows, ck = run_policy(core, cases, p, rounds, page_size)
        all_rows.extend(rows)
        checks[p] = ck
        print(f"policy={p}: {len(rows)} runs, free_ok={ck['free_pages_after_clear']}", flush=True)
        shared_cancel[p] = run_shared_cancel(core, streams, p, page_size)
        logits_check[p] = cached_logits_check(core, logit_prompt, ref_logits)
        cache_stats_by_policy[p] = (
            core.prefix_cache.summary() if core.prefix_cache is not None else None
        )
        _release_core(core)
        del core

    with (path / "runs.jsonl").open("w", encoding="utf8") as fp:
        for row in all_rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    # 汇总：每个 policy × case × turn 的中位数
    summary: dict = {"policies": {}}
    for p in policy_names:
        policy_rows = [r for r in all_rows if r["policy"] == p]
        cases_summary: dict = {}
        case_totals: dict = {}
        totals = {"prompt_tokens": 0, "prefix_tokens": 0, "recompute_tokens": 0}
        for case in [c["name"] for c in cases]:
            crows = [r for r in policy_rows if r["case"] == case]
            turns = []
            for turn in sorted({r["turn"] for r in crows}):
                trows = [r for r in crows if r["turn"] == turn]
                entry = {
                    "turn": turn,
                    "prompt_tokens": trows[0]["prompt_tokens"],
                    "prefix_tokens_median": round(statistics.median(r["prefix_tokens"] for r in trows), 3),
                    "recompute_tokens_median": round(statistics.median(r["recompute_tokens"] for r in trows), 3),
                    "ttft_ms_median": round(statistics.median(r["ttft_ms"] for r in trows), 3),
                    "cache_resident_pages_median": round(statistics.median(r["cache_resident_pages"] for r in trows), 3),
                    "expected_prefix_tokens": trows[0]["expected_prefix_tokens"],
                }
                turns.append(entry)
            cases_summary[case] = turns
            for turn in range(len(turns)):
                tr = [r for r in crows if r["turn"] == turn]
                totals["prompt_tokens"] += sum(r["prompt_tokens"] for r in tr)
                totals["prefix_tokens"] += sum(r["prefix_tokens"] for r in tr)
                totals["recompute_tokens"] += sum(r["recompute_tokens"] for r in tr)
            cp = sum(r["prompt_tokens"] for r in crows)
            cx = sum(r["prefix_tokens"] for r in crows)
            case_totals[case] = {
                "prompt_tokens": cp,
                "prefix_tokens": cx,
                "reuse_ratio": cx / cp if cp else 0.0,
            }
        stats = {
            "reuse_ratio": (totals["prefix_tokens"] / totals["prompt_tokens"]
                            if totals["prompt_tokens"] else 0.0),
            "total_prompt_tokens": totals["prompt_tokens"],
            "total_prefix_tokens": totals["prefix_tokens"],
            "total_recompute_tokens": totals["recompute_tokens"],
            "cases": case_totals,
            "cache_stats": cache_stats_by_policy[p],
        }
        summary["policies"][p] = {"cases": cases_summary, "stats": stats}
    summary["shared_cancel"] = shared_cancel
    summary["logits_check"] = logits_check

    # 检查：输出对齐、复用页数精确、隔离域零命中、页账归零
    off_outputs = {
        (r["repeat"], r["case"], r["turn"]): tuple(r["output_ids"])
        for r in all_rows if r["policy"] == "off"
    }
    same_outputs = all(
        tuple(r["output_ids"]) == off_outputs.get((r["repeat"], r["case"], r["turn"]))
        for r in all_rows
    )
    pressure_rows = [r for r in all_rows if r["case"] == "eviction_pressure"]
    eviction_ok = all(
        any(r["policy"] == p and r["cache_evictions"] > 0 for r in pressure_rows)
        for p in policy_names if p != "off"
    )
    off_cancel = shared_cancel.get("off")
    shared_cancel_ok = all(
        v["survivor_finished"] and v["free_ok"]
        and (off_cancel is None or v["survivor_output_ids"] == off_cancel["survivor_output_ids"])
        for v in shared_cancel.values()
    )
    shared_cancel_reused = all(
        v["survivor_prefix_tokens"] > 0 for p, v in shared_cancel.items() if p != "off"
    )
    cvl_rows = [r for r in all_rows if r["case"] == "cost_vs_lru"]
    cvl_query_turn = max((r["turn"] for r in cvl_rows), default=-1)
    cvl_query_reuse = {
        p: statistics.median(
            r["prefix_tokens"] for r in cvl_rows
            if r["policy"] == p and r["turn"] >= cvl_query_turn - 1
        ) if any(r["policy"] == p for r in cvl_rows) else None
        for p in policy_names
    }
    checks_out = {
        "same_outputs": same_outputs,
        "hit_expected": all(r["hit_expected"] for r in all_rows),
        "within_max_reuse": all(r["within_max_reuse"] for r in all_rows),
        "domain_isolation_zero_hits": all(
            r["prefix_tokens"] == 0 for r in all_rows
            if r["case"] == "domain_isolation" and r["turn"] in (0, 1)
            and r["policy"] != "off"
        ),
        "eviction_pressure_exercised": eviction_ok,
        "evictions_by_policy": {
            p: max((r["cache_evictions"] for r in pressure_rows if r["policy"] == p), default=0)
            for p in policy_names
        },
        "shared_cancel_ok": shared_cancel_ok,
        "shared_cancel_reused_prefix": shared_cancel_reused,
        "logits_check_ok": all(v["ok"] for v in logits_check.values()),
        "logits_relative_l2": {p: round(v["relative_l2"], 5) for p, v in logits_check.items()},
        "cost_vs_lru_query_reuse": {
            p: (round(v, 1) if v is not None else None) for p, v in cvl_query_reuse.items()
        },
        "free_pages_after_clear": all(c["free_pages_after_clear"] for c in checks.values()),
        "free_pages": {p: c["free_pages"] for p, c in checks.items()},
        "total_pages": {p: c["total_pages"] for p, c in checks.items()},
        "runs": len(all_rows),
        "expected_runs": rounds * len(policy_names) * sum(len(c["requests"]) for c in cases),
        "policy_names": policy_names,
    }
    save("summary.json", summary)
    save("check.json", checks_out)
    return summary, checks_out


def report(path: str | Path, summary: dict, check: dict) -> bool:
    path = Path(path)
    fields = [
        "policy", "case", "turn", "prompt_tokens", "prefix_tokens", "recompute_tokens",
        "ttft_ms", "expected_prefix_tokens",
    ]
    print("\nM4 前缀缓存对照（多轮中位数）")
    print("  policy   case              turn  输入token  复用token  重算token  TTFT(ms)  期望复用")
    with (path / "summary.csv").open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for policy, data in summary["policies"].items():
            for case, turns in data["cases"].items():
                for t in turns:
                    row = {
                        "policy": policy, "case": case, "turn": t["turn"],
                        "prompt_tokens": t["prompt_tokens"],
                        "prefix_tokens": t["prefix_tokens_median"],
                        "recompute_tokens": t["recompute_tokens_median"],
                        "ttft_ms": t["ttft_ms_median"],
                        "expected_prefix_tokens": t["expected_prefix_tokens"],
                    }
                    writer.writerow(row)
                    print(
                        f"{policy:>7} {case:<16} {t['turn']:>3} {t['prompt_tokens']:>9} "
                        f"{t['prefix_tokens_median']:>9.1f} {t['recompute_tokens_median']:>10.1f} "
                        f"{t['ttft_ms_median']:>9.2f} {str(t['expected_prefix_tokens']):>9}"
                    )
    ok = (
        check["same_outputs"]
        and check["hit_expected"]
        and check["within_max_reuse"]
        and check["domain_isolation_zero_hits"]
        and check.get("eviction_pressure_exercised", True)
        and check.get("shared_cancel_ok", True)
        and check.get("shared_cancel_reused_prefix", True)
        and check.get("logits_check_ok", True)
        and check["free_pages_after_clear"]
        and check["runs"] == check["expected_runs"]
    )
    if ok:
        for policy, data in summary["policies"].items():
            s = data["stats"]
            pressure = s.get("cases", {}).get("eviction_pressure", {})
            print(
                f"policy={policy} 复用比例={s['reuse_ratio']:.1%} "
                f"总复用token={s['total_prefix_tokens']} 总重算token={s['total_recompute_tokens']} "
                f"淘汰={check.get('evictions_by_policy', {}).get(policy, 0)} "
                f"eviction_pressure复用比例={pressure.get('reuse_ratio', 0.0):.1%}"
            )
    else:
        print("REVIEW_REQUIRED · 请检查 check.json 与 summary.json")
    return ok


def make_gpu_factory(model_path: str | None, dtype: torch.dtype, num_pages: int, page_size: int):
    if model_path is None:
        from modelscope import snapshot_download

        model_path = snapshot_download("Qwen/Qwen3-4B", allow_patterns=[
            "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
            "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json",
        ])

    def make_core(policy: str) -> ModelCore:
        return ModelCore(EngineConfig(
            str(model_path), device="cuda", dtype=dtype,
            num_pages=num_pages, page_size=page_size, prefix_cache=policy,
        ))

    return make_core, str(model_path)


def make_smoke_factory(page_size: int):
    from safetensors.torch import save_file

    torch.set_num_threads(min(2, torch.get_num_threads()))
    torch.manual_seed(17)
    cfg = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
               num_attention_heads=4, num_key_value_heads=2, head_dim=8,
               vocab_size=64, max_position_embeddings=4096, rms_norm_eps=1e-6,
               tie_word_embeddings=False)
    tmp = tempfile.TemporaryDirectory()
    (Path(tmp.name) / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    save_file(Qwen3ForCausalLM(cfg).state_dict(), str(Path(tmp.name) / "model.safetensors"))

    def make_core(policy: str) -> ModelCore:
        return ModelCore(EngineConfig(
            tmp.name, page_size=page_size, num_pages=64, prefix_cache=policy,
        ))

    return make_core, tmp


def main() -> None:
    ap = argparse.ArgumentParser(description="M4 多轮前缀缓存实验")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--model", help="本地 HF 权重目录，跳过下载")
    mode.add_argument("--smoke-test", action="store_true", help="CPU 随机小模型离线自检")
    ap.add_argument("--out", type=Path, help="保存结果的父目录，默认当前目录")
    ap.add_argument("--rounds", type=int, default=3, help="每个策略的测量轮数")
    ap.add_argument("--policies", default="off,lru,fifo,cost",
                    help="逗号分隔策略: off,lru,fifo,cost")
    args = ap.parse_args()

    if args.rounds < 1:
        ap.error("--rounds 至少为 1")
    if not __debug__:
        ap.error("请移除 -O 参数，保留页回收等断言")
    policies = [x.strip() for x in args.policies.split(",") if x.strip()]
    if not policies:
        ap.error("--policies 不能为空")
    for p in policies:
        if p not in ("off", "lru", "fifo", "cost"):
            ap.error(f"未知策略: {p}")

    label = "cpu_smoke" if args.smoke_test else "gpu"
    page_size = 4 if args.smoke_test else 256
    path = (args.out or Path.cwd()) / f"llmgo_m4cache_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    path.mkdir(parents=True, exist_ok=False)
    print("输出目录", path.resolve(), flush=True)

    tmp = None
    try:
        versions = {}
        for pkg in ("torch", "modelscope", "safetensors", "transformers"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = None
        if args.smoke_test:
            make_core, tmp = make_smoke_factory(page_size)
            device_name = "cpu"
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("未检测到 CUDA，请使用魔搭 GPU 环境。仅验证流程可加 --smoke-test")
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            make_core, model_path = make_gpu_factory(args.model, dtype, 64, page_size)
            device_name = torch.cuda.get_device_name()
            print("GPU", device_name, "PyTorch", torch.__version__, "dtype", dtype, flush=True)
            cfg_file = Path(model_path) / "config.json"
            (path / "model_config.sha256").write_text(
                hashlib.sha256(cfg_file.read_bytes()).hexdigest(), encoding="utf8"
            )
        versions.update(
            mode=label, device=device_name if not args.smoke_test else "cpu",
            torch=str(torch.__version__), python=platform.python_version(),
            model="random" if args.smoke_test else (args.model or "Qwen/Qwen3-4B"),
            page_size=page_size, rounds=args.rounds, policies=policies,
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        (path / "versions.json").write_text(json.dumps(versions, indent=2, ensure_ascii=False), encoding="utf8")
        summary, check = experiment(make_core, path, args.rounds, policies, page_size, args.smoke_test)
        ok = report(path, summary, check)
    except (Exception, KeyboardInterrupt):
        (path / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        print("LLMGO_FAILED · 请查看诊断包中的 error.txt", flush=True)
        raise
    finally:
        if tmp is not None:
            tmp.cleanup()
        archive = shutil.make_archive(str(path) + "_results", "zip", path)
        print("结果包", archive, flush=True)

    print("LLMGO_COMPLETE" if ok else "REVIEW_REQUIRED", label)


if __name__ == "__main__":
    main()
