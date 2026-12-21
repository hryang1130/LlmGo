"""负载发生器：向执行器打并发流式请求，统计 TTFT / ITL / goodput。

闭环模式（固定并发 N 个 worker 循环取任务），与 M4 的 A/B/C/D 对照共用同一脚本。

用法：
  python -m experiment.M1.bench --num-requests 32 --concurrency 8 --prompt-lens 64,256,768 \
      --max-tokens 128 --out out/experiments

输出：每个请求一条 JSONL + 一份 summary JSON（含 percentiles 与 SLO goodput）。
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import threading
import time
from dataclasses import dataclass, field

FILLER = ("In a paged attention runtime, the block manager hands out fixed size pages "
          "and the scheduler admits requests only while free pages remain. ")


@dataclass
class Record:
    idx: int
    prompt_tokens_est: int
    ok: bool = True
    ttft: float = 0.0
    e2e: float = 0.0
    chunk_times: list[float] = field(default_factory=list)
    error: str = ""

    @property
    def tokens(self) -> int:
        return len(self.chunk_times)

    @property
    def itl(self) -> list[float]:
        return [b - a for a, b in zip(self.chunk_times, self.chunk_times[1:])]


def _prompt_for(n_tokens: int) -> str:
    # FILLER 每条约 20 token，按需重复到目标量级
    return FILLER * max(1, n_tokens // 20)


def _post_stream(host: str, port: int, body: dict, timeout: float = 600.0) -> Record:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    payload = json.dumps(body, ensure_ascii=False).encode()
    t_send = time.perf_counter()
    rec = Record(idx=-1, prompt_tokens_est=body.get("max_tokens", 0))
    try:
        conn.request("POST", "/v1/completions", payload,
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        resp = conn.getresponse()
        if resp.status != 200:
            rec.ok = False
            rec.error = f"HTTP {resp.status}: {resp.read()[:200]!r}"
            return rec
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data: "):
                continue
            data = line[6:]
            if data == b"[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            now = time.perf_counter()
            if rec.ttft == 0.0:
                rec.ttft = now - t_send
            text = obj.get("choices", [{}])[0].get("text", "")
            if text:
                rec.chunk_times.append(now)
        rec.e2e = time.perf_counter() - t_send
        if not rec.chunk_times:
            rec.ok = False
            rec.error = "no tokens"
    except Exception as exc:  # noqa: BLE001 —— 压测脚本要容忍连接异常
        rec.ok = False
        rec.error = repr(exc)
    finally:
        conn.close()
    return rec


def _pct(v: list[float], p: float) -> float:
    if not v:
        return 0.0
    s = sorted(v)
    return s[min(len(s) - 1, max(0, int(round(p / 100 * (len(s) - 1)))))]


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
    ap.add_argument("--itl-slo", type=float, default=0.05, help="秒")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out/experiments")
    args = ap.parse_args()

    lens = [int(x) for x in args.prompt_lens.split(",") if x.strip()]
    rng = random.Random(args.seed)
    records: list[Record] = [Record(idx=i, prompt_tokens_est=0) for i in range(args.num_requests)]
    lock = threading.Lock()
    cursor = 0
    t0 = time.perf_counter()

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
            rec = _post_stream(args.host, args.port, body)
            rec.idx = i
            rec.prompt_tokens_est = n
            records[i] = rec
            if not rec.ok:
                print(f"  req {i} failed: {rec.error}")

    threads = [threading.Thread(target=worker) for _ in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0

    ok = [r for r in records if r.ok]
    ttfts = [r.ttft for r in ok]
    itls = [x for r in ok for x in r.itl]
    good = [r for r in ok if r.ttft <= args.ttft_slo
            and (not r.itl or _pct(r.itl, 99) <= args.itl_slo)]
    total_tokens = sum(r.tokens for r in ok)

    summary = {
        "config": {
            "num_requests": args.num_requests, "concurrency": args.concurrency,
            "prompt_lens": lens, "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "ttft_slo": args.ttft_slo, "itl_slo": args.itl_slo,
        },
        "wall_sec": wall,
        "requests": {"ok": len(ok), "failed": len(records) - len(ok), "good": len(good)},
        "latency": {
            "ttft_p50": _pct(ttfts, 50), "ttft_p95": _pct(ttfts, 95), "ttft_p99": _pct(ttfts, 99),
            "itl_p50": _pct(itls, 50), "itl_p95": _pct(itls, 95), "itl_p99": _pct(itls, 99),
            "e2e_p50": _pct([r.e2e for r in ok], 50),
            "e2e_p95": _pct([r.e2e for r in ok], 95),
        },
        "throughput": {
            "output_tokens": total_tokens,
            "output_tokens_per_sec": total_tokens / wall if wall else 0.0,
            "req_per_sec": len(ok) / wall if wall else 0.0,
            "goodput_req_per_sec": len(good) / wall if wall else 0.0,
        },
    }

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    summary_path = os.path.join(args.out, f"bench-{stamp}.json")
    jsonl_path = os.path.join(args.out, f"bench-{stamp}.jsonl")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({
                "idx": r.idx, "ok": r.ok, "prompt_tokens_est": r.prompt_tokens_est,
                "ttft": r.ttft, "e2e": r.e2e, "tokens": r.tokens,
                "itl_p99": _pct(r.itl, 99), "error": r.error,
            }, ensure_ascii=False) + "\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"summary: {summary_path}\nper-request: {jsonl_path}")


if __name__ == "__main__":
    main()
