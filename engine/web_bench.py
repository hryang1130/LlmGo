"""服务端闭环压测：供 WebUI /api/bench 调用，仅依赖标准库。

由执行器进程内的 HTTP 线程发起本地回环请求，避免浏览器并发/计时误差；
指标口径与 experiment/M1/bench.py 一致：TTFT 从发送到首个非空文本帧，
ITL 取相邻非空文本帧间隔，goodput 需同时满足 TTFT/ITL SLO。
"""

from __future__ import annotations

import http.client
import json
import threading
import time

FILLER = (
    "In a paged attention runtime, the block manager hands out fixed size pages "
    "and the scheduler admits requests only while free pages remain. "
)


def _prompt_for(n_tokens: int) -> str:
    return FILLER * max(1, n_tokens // 20)


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return s[k]


def _as_int(value, default: int, lo: int, hi: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError):
        n = default
    return max(lo, min(hi, n))


def _as_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize_request(body: dict) -> dict:
    prompt_lens = body.get("prompt_lens") or [64, 256, 768]
    if isinstance(prompt_lens, str):
        prompt_lens = [x.strip() for x in prompt_lens.split(",") if x.strip()]
    try:
        lens = [max(1, min(8192, int(x))) for x in prompt_lens]
    except (TypeError, ValueError):
        lens = [64, 256, 768]
    if not lens:
        lens = [64, 256, 768]
    return {
        "num_requests": _as_int(body.get("num_requests"), 16, 1, 512),
        "concurrency": _as_int(body.get("concurrency"), 4, 1, 64),
        "prompt_lens": lens,
        "max_tokens": _as_int(body.get("max_tokens"), 64, 1, 4096),
        "temperature": _as_float(body.get("temperature"), 0.0),
        "ttft_slo_ms": _as_float(body.get("ttft_slo_ms"), 500.0),
        "itl_slo_ms": _as_float(body.get("itl_slo_ms"), 50.0),
        "domain": str(body.get("domain") or "default"),
    }


def _post_stream(port: int, cfg: dict, idx: int, prompt_tokens_est: int) -> dict:
    body = {
        "prompt": _prompt_for(prompt_tokens_est),
        "max_tokens": cfg["max_tokens"],
        "temperature": cfg["temperature"],
        "stream": True,
    }
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if cfg["domain"]:
        headers["X-Cache-Domain"] = cfg["domain"]
    rec = {
        "idx": idx, "ok": True, "prompt_tokens_estimate": prompt_tokens_est,
        "ttft_ms": 0.0, "e2e_ms": 0.0, "tokens": 0, "chunks": 0,
        "itl_mean_ms": 0.0, "itl_p99_ms": 0.0, "error": "",
    }
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600.0)
    t_send = time.perf_counter()
    chunk_times: list[float] = []
    usage_tokens = 0
    ttft = 0.0
    try:
        conn.request("POST", "/v1/completions", payload, headers)
        resp = conn.getresponse()
        if resp.status != 200:
            rec["ok"] = False
            rec["error"] = f"HTTP {resp.status}: {resp.read()[:200]!r}"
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
            choices = obj.get("choices") or [{}]
            text = choices[0].get("text") or ""
            if not text:
                delta = choices[0].get("delta") or {}
                text = delta.get("content") or ""
            if text:
                if ttft == 0.0:
                    ttft = now - t_send
                chunk_times.append(now)
            usage = obj.get("usage") or (choices[0].get("usage") if choices else None)
            if isinstance(usage, dict) and usage.get("completion_tokens"):
                usage_tokens = int(usage["completion_tokens"])
        rec["e2e_ms"] = (time.perf_counter() - t_send) * 1000.0
        rec["ttft_ms"] = ttft * 1000.0
        rec["chunks"] = len(chunk_times)
        rec["tokens"] = usage_tokens or len(chunk_times)
        if len(chunk_times) >= 2:
            itls = [(b - a) * 1000.0 for a, b in zip(chunk_times, chunk_times[1:])]
            rec["_itls"] = itls
            rec["itl_mean_ms"] = sum(itls) / len(itls)
            rec["itl_p99_ms"] = _pct(itls, 99)
        if not chunk_times:
            rec["ok"] = False
            rec["error"] = "no tokens"
    except Exception as exc:  # noqa: BLE001 —— 压测要容忍连接异常
        rec["ok"] = False
        rec["e2e_ms"] = (time.perf_counter() - t_send) * 1000.0
        rec["error"] = repr(exc)
    finally:
        conn.close()
    return rec


def run_bench(port: int, raw_body: dict) -> dict:
    cfg = normalize_request(raw_body)
    n = cfg["num_requests"]
    lens = cfg["prompt_lens"]
    records: list[dict | None] = [None] * n
    cursor = 0
    lock = threading.Lock()
    t0 = time.perf_counter()

    def worker() -> None:
        nonlocal cursor
        while True:
            with lock:
                if cursor >= n:
                    return
                i = cursor
                cursor += 1
            n_est = lens[i % len(lens)]
            records[i] = _post_stream(port, cfg, i, n_est)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(cfg["concurrency"])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = max(1e-9, time.perf_counter() - t0)
    rows = [r for r in records if r is not None]
    ok = [r for r in rows if r["ok"]]
    ttfts = [r["ttft_ms"] for r in ok]
    all_itls = [x for r in rows for x in r.get("_itls", [])]
    for r in rows:
        r.pop("_itls", None)
    good = [
        r for r in ok
        if r["ttft_ms"] <= cfg["ttft_slo_ms"]
        and (r["chunks"] < 2 or r["itl_p99_ms"] <= cfg["itl_slo_ms"])
    ]
    total_tokens = sum(r["tokens"] for r in ok)
    e2es = [r["e2e_ms"] for r in ok]
    return {
        "config": cfg,
        "wall_sec": wall,
        "requests": {"total": len(rows), "ok": len(ok), "failed": len(rows) - len(ok), "good": len(good)},
        "latency": {
            "ttft_p50_ms": _pct(ttfts, 50), "ttft_p95_ms": _pct(ttfts, 95), "ttft_p99_ms": _pct(ttfts, 99),
            "itl_p50_ms": _pct(all_itls, 50), "itl_p95_ms": _pct(all_itls, 95),
            "itl_p99_ms": _pct(all_itls, 99),
            "e2e_p50_ms": _pct(e2es, 50), "e2e_p95_ms": _pct(e2es, 95),
        },
        "throughput": {
            "output_tokens": total_tokens,
            "output_tokens_per_sec": total_tokens / wall,
            "req_per_sec": len(ok) / wall,
            "goodput_req_per_sec": len(good) / wall,
        },
        "records": rows,
    }
