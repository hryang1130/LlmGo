"""负载发生器：向执行器打并发/回放请求，统计 TTFT / ITL / TPOT / goodput。

闭环模式（固定并发 N 个 worker 循环取任务）用于常规压测；提供 --trace 时按
trace.jsonl 的计划到达时间 t0 + at_ms 绝对时刻发请求（开环回放，不等待上一条
完成）。计时口径（docs/01-llmgo-serving.md 7.2）：
- TTFT 从实际发送到首个非空内容帧，跳过角色帧、空帧、终止帧；
- token 数优先取尾帧 usage.completion_tokens，缺失时单独标记帧数近似；
- ITL 取逐帧到达差，TPOT = (末个内容时间 - 首个内容时间)/(N-1)，N>=2；
- 缺 [DONE]、缺 finish_reason、超时、断流都判失败，不计入达标数；
- goodput 只统计完整成功且 TTFT/TPOT 均达标（且 N>=2）的请求。

输出：每个请求一条 JSONL（含 token 到达时刻、结束原因、状态）+ 一份 summary JSON。
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

FILLER = (
    "In a paged attention runtime, the block manager hands out fixed size pages "
    "and the scheduler admits requests only while free pages remain. "
)


@dataclass
class Record:
    idx: int
    prompt_tokens_est: int
    ok: bool = True
    status: str = "ok"            # ok | timeout | disconnect | http_error | no_tokens | missing_done | missing_finish_reason | error
    ttft: float = 0.0             # seconds from send to first non-empty content
    e2e: float = 0.0              # seconds from send to stream EOF
    tpot: float = 0.0             # seconds per output token (N >= 2)
    tpot_valid: bool = False
    tokens: int = 0               # actual completion tokens (usage, else frame count)
    frames: int = 0               # non-empty content frames
    prompt_tokens: int = 0        # actual prompt tokens from usage if provided
    itl: list[float] = field(default_factory=list)  # frame intervals, seconds
    chunk_times: list[float] = field(default_factory=list)  # absolute perf_counter content times
    token_times_ms: list[float] = field(default_factory=list)  # content offsets from send
    finish_reason: str = ""
    done_received: bool = False
    error: str = ""
    req_id: str = ""
    planned_at_ms: float | None = None
    sent_at_ms: float | None = None
    send_delay_ms: float | None = None

    @property
    def tokens_is_estimate(self) -> bool:
        return self.tokens == self.frames and self.tokens > 0


def parse_sse_timed(timed_lines: list[tuple[float, bytes]], t_send: float) -> dict:
    """解析已带到达时刻的 SSE 行，返回计时/终止字段（纯函数，便于单测）。"""
    ttft: float | None = None
    chunk_times: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    finish_reason = ""
    done = False
    frames = 0
    for t, raw in timed_lines:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data == "[DONE]":
            done = True
            continue
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        usage = obj.get("usage") or {}
        if isinstance(usage, dict):
            if usage.get("prompt_tokens"):
                prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens"):
                completion_tokens = int(usage["completion_tokens"])
        choices = obj.get("choices") or []
        if not choices:
            continue
        choice = choices[0] or {}
        if choice.get("finish_reason"):
            finish_reason = str(choice["finish_reason"])
        text = choice.get("text")
        if text is None:
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
        if text:
            if ttft is None:
                ttft = t - t_send
            chunk_times.append(t)
            frames += 1
    return {
        "ttft": ttft,
        "chunk_times": chunk_times,
        "frames": frames,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "done": done,
    }


def _post_stream(
    host: str,
    port: int,
    body: dict,
    timeout: float = 600.0,
    idx: int = -1,
    prompt_tokens_est: int = 0,
    domain: str = "default",
    req_id: str = "",
) -> Record:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if domain:
        headers["X-Cache-Domain"] = domain
    if req_id:
        headers["X-Request-ID"] = req_id
    rec = Record(idx=idx, prompt_tokens_est=prompt_tokens_est, req_id=req_id)
    t_send = time.perf_counter()
    timed_lines: list[tuple[float, bytes]] = []
    try:
        conn.request("POST", "/v1/completions", payload, headers)
        resp = conn.getresponse()
        if resp.status != 200:
            rec.ok = False
            rec.status = "http_error"
            rec.error = f"HTTP {resp.status}: {resp.read()[:200]!r}"
            rec.e2e = time.perf_counter() - t_send
            return rec
        while True:
            line = resp.readline()
            if not line:
                break
            timed_lines.append((time.perf_counter(), line))
        rec.e2e = time.perf_counter() - t_send
        parsed = parse_sse_timed(timed_lines, t_send)
        rec.prompt_tokens = parsed["prompt_tokens"]
        rec.finish_reason = parsed["finish_reason"]
        rec.done_received = parsed["done"]
        rec.frames = parsed["frames"]
        rec.tokens = parsed["completion_tokens"] or parsed["frames"]
        rec.ttft = parsed["ttft"] or 0.0
        rec.chunk_times = parsed["chunk_times"]
        rec.token_times_ms = [(t - t_send) * 1000.0 for t in parsed["chunk_times"]]
        times = parsed["chunk_times"]
        if len(times) >= 2:
            rec.itl = [b - a for a, b in zip(times, times[1:])]
        n = rec.tokens
        if n >= 2 and times:
            # TPOT 按实际输出 token 数 N 计算；合帧时标注为客户端近似
            rec.tpot = (times[-1] - times[0]) / (n - 1)
            rec.tpot_valid = True
        if parsed["ttft"] is None:
            rec.ok = False
            rec.status = "no_tokens"
            rec.error = "no tokens"
        elif not parsed["done"]:
            rec.ok = False
            rec.status = "missing_done"
            rec.error = "missing [DONE]"
        elif not parsed["finish_reason"]:
            rec.ok = False
            rec.status = "missing_finish_reason"
            rec.error = "missing finish_reason"
    except (TimeoutError, socket.timeout) as exc:
        rec.ok = False
        rec.status = "timeout"
        rec.error = f"timeout: {exc}"
        rec.e2e = time.perf_counter() - t_send
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as exc:
        rec.ok = False
        rec.status = "disconnect"
        rec.error = repr(exc)
        rec.e2e = time.perf_counter() - t_send
    except Exception as exc:  # noqa: BLE001 —— 压测要容忍连接异常
        rec.ok = False
        rec.status = "error"
        rec.error = repr(exc)
        rec.e2e = time.perf_counter() - t_send
    finally:
        conn.close()
    return rec


def _prompt_for(n_tokens: int) -> str:
    # FILLER 每条约 20 token，按需重复到目标量级
    return FILLER * max(1, n_tokens // 20)


def _pct(v: list[float], p: float) -> float:
    if not v:
        return 0.0
    s = sorted(v)
    return s[min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))]


def summarize(
    records: list[Record],
    wall_sec: float,
    ttft_slo: float,
    tpot_slo: float,
    config: dict | None = None,
) -> dict:
    ok = [r for r in records if r.ok]
    ttfts = [r.ttft for r in ok]
    itls = [x for r in ok for x in r.itl]
    tpots = [r.tpot for r in ok if r.tpot_valid]
    e2es = [r.e2e for r in ok]
    good = [
        r for r in ok
        if r.tokens >= 2 and r.tpot_valid
        and r.ttft <= ttft_slo and r.tpot <= tpot_slo
    ]
    single_token = [r for r in ok if r.tokens < 2]
    total_tokens = sum(r.tokens for r in ok)
    error_counts: dict[str, int] = {}
    for r in records:
        if not r.ok:
            error_counts[r.status] = error_counts.get(r.status, 0) + 1
    return {
        "config": config or {},
        "wall_sec": wall_sec,
        "requests": {
            "total": len(records), "ok": len(ok), "failed": len(records) - len(ok),
            "good": len(good), "single_token": len(single_token),
        },
        "errors": error_counts,
        "latency": {
            "ttft_p50": _pct(ttfts, 50), "ttft_p95": _pct(ttfts, 95), "ttft_p99": _pct(ttfts, 99),
            "itl_p50": _pct(itls, 50), "itl_p95": _pct(itls, 95), "itl_p99": _pct(itls, 99),
            "tpot_p50": _pct(tpots, 50), "tpot_p95": _pct(tpots, 95), "tpot_p99": _pct(tpots, 99),
            "e2e_p50": _pct(e2es, 50), "e2e_p95": _pct(e2es, 95),
        },
        "throughput": {
            "output_tokens": total_tokens,
            "output_tokens_per_sec": total_tokens / wall_sec if wall_sec else 0.0,
            "req_per_sec": len(ok) / wall_sec if wall_sec else 0.0,
            "goodput_req_per_sec": len(good) / wall_sec if wall_sec else 0.0,
        },
    }


def _record_json(r: Record) -> dict:
    return {
        "idx": r.idx, "req_id": r.req_id, "ok": r.ok, "status": r.status,
        "prompt_tokens_est": r.prompt_tokens_est, "prompt_tokens": r.prompt_tokens,
        "tokens": r.tokens, "frames": r.frames, "tokens_is_estimate": r.tokens_is_estimate,
        "ttft": r.ttft, "tpot": r.tpot, "e2e": r.e2e,
        "itl_p99": _pct(r.itl, 99), "finish_reason": r.finish_reason,
        "done_received": r.done_received, "error": r.error,
        "planned_at_ms": r.planned_at_ms, "sent_at_ms": r.sent_at_ms,
        "send_delay_ms": r.send_delay_ms, "token_times_ms": r.token_times_ms,
    }


def load_trace(path: str) -> list[dict]:
    trace_path = Path(path)
    items: list[dict] = []
    for lineno, raw in enumerate(trace_path.read_text(encoding="utf8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid json: {exc}") from exc
        prompt = obj.get("prompt")
        if prompt is None and obj.get("prompt_ref"):
            ref = Path(obj["prompt_ref"])
            candidates = [ref] if ref.is_absolute() else [trace_path.parent / ref, Path.cwd() / ref]
            for cand in candidates:
                if cand.exists():
                    prompt = cand.read_text(encoding="utf8")
                    break
            if prompt is None:
                raise ValueError(f"{path}:{lineno}: prompt_ref not found: {obj['prompt_ref']}")
        if prompt is None:
            raise ValueError(f"{path}:{lineno}: missing prompt or prompt_ref")
        items.append({
            "id": str(obj.get("id", f"req-{lineno}")),
            "at_ms": float(obj.get("at_ms", 0.0)),
            "prompt": prompt,
            "input_tokens": int(obj.get("input_tokens", 0) or 0),
            "max_tokens": int(obj.get("max_tokens", 0) or 0),
            "temperature": float(obj.get("temperature", 0.0) or 0.0),
            "domain": str(obj.get("domain", "default") or "default"),
            "class": str(obj.get("class", "")),
            "session": str(obj.get("session", "")),
            "turn": obj.get("turn"),
        })
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--num-requests", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--prompt-lens", default="64,256,768", help="逗号分隔，轮转使用")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--ttft-slo", type=float, default=0.5, help="秒")
    ap.add_argument("--tpot-slo", type=float, default=0.05, help="秒")
    ap.add_argument("--itl-slo", type=float, default=0.05, help="秒（兼容保留）")
    ap.add_argument("--timeout", type=float, default=600.0, help="单请求超时秒数")
    ap.add_argument("--trace", help="trace.jsonl 路径；提供时按 at_ms 开环回放")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/experiments")
    args = ap.parse_args()

    records: list[Record] = []
    t0 = time.perf_counter()
    if args.trace:
        items = load_trace(args.trace)
        records = [
            Record(idx=i, prompt_tokens_est=item["input_tokens"], req_id=item["id"])
            for i, item in enumerate(items)
        ]

        def replay(i: int, item: dict) -> None:
            target = t0 + item["at_ms"] / 1000.0
            delay = target - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            sent_at = (time.perf_counter() - t0) * 1000.0
            rec = records[i]
            rec.planned_at_ms = item["at_ms"]
            rec.sent_at_ms = sent_at
            rec.send_delay_ms = max(0.0, sent_at - item["at_ms"])
            body = {
                "prompt": item["prompt"],
                "max_tokens": item["max_tokens"] or args.max_tokens,
                "temperature": item["temperature"] if item["temperature"] else args.temperature,
                "stream": True,
            }
            out = _post_stream(
                args.host, args.port, body, timeout=args.timeout,
                idx=i, prompt_tokens_est=item["input_tokens"],
                domain=item["domain"], req_id=item["id"],
            )
            out.planned_at_ms = rec.planned_at_ms
            out.sent_at_ms = rec.sent_at_ms
            out.send_delay_ms = rec.send_delay_ms
            out.req_id = item["id"]
            records[i] = out

        threads = [threading.Thread(target=replay, args=(i, item)) for i, item in enumerate(items)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
        records = [Record(idx=i, prompt_tokens_est=0) for i in range(args.num_requests)]
        cursor = 0
        lock = threading.Lock()

        def worker() -> None:
            nonlocal cursor
            while True:
                with lock:
                    if cursor >= args.num_requests:
                        return
                    i = cursor
                    cursor += 1
                n = lens[i % len(lens)]
                body = {
                    "prompt": _prompt_for(n),
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "stream": True,
                }
                rec = _post_stream(
                    args.host, args.port, body, timeout=args.timeout,
                    idx=i, prompt_tokens_est=n, req_id=f"bench-{i}",
                )
                rec.idx = i
                rec.prompt_tokens_est = n
                records[i] = rec
                if not rec.ok:
                    print(f"  req {i} failed ({rec.status}): {rec.error}")

        threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    wall = max(1e-9, time.perf_counter() - t0)

    cfg = {
        "mode": "trace" if args.trace else "closed_loop",
        "num_requests": len(records), "concurrency": args.concurrency,
        "prompt_lens": [int(x) for x in args.prompt_lens.split(",") if x.strip()],
        "max_tokens": args.max_tokens, "temperature": args.temperature,
        "ttft_slo": args.ttft_slo, "tpot_slo": args.tpot_slo, "itl_slo": args.itl_slo,
        "timeout": args.timeout, "trace": args.trace, "seed": args.seed,
    }
    summary = summarize(records, wall, args.ttft_slo, args.tpot_slo, cfg)

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    summary_path = os.path.join(args.out, f"bench-{stamp}.json")
    jsonl_path = os.path.join(args.out, f"bench-{stamp}.jsonl")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(_record_json(r), ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"summary: {summary_path}\nper-request: {jsonl_path}")


if __name__ == "__main__":
    main()
