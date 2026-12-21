"""自研执行器的 HTTP 服务（OpenAI 兼容 + SSE），替代一期的 llama-server。

只依赖标准库：一个 ThreadingHTTPServer + 调度线程。HTTP 线程做协议与
detokenize，调度线程独占 GPU 与 KV 池，两者通过 Request.events 队列通信；
SSE 写失败（客户端断连）即触发 cancel，页在下一步回收。

端点：
    GET  /healthz               健康 + KV 余量
    GET  /v1/models             模型列表（网关透传）
    GET  /metrics               调度器实时指标（M4 出数用）
    POST /v1/chat/completions   OpenAI 兼容，stream=true 走 SSE
    POST /v1/completions        纯文本补全，压测脚本用
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from .backends import BackendUnavailable
from .config import EngineConfig
from .core import ModelCore
from .profiles import PROFILES, resolve_profile
from .scheduler import Scheduler
from .web_bench import run_bench

_DTYPE = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
_WEB_DIR = Path(__file__).resolve().parent / "web"
_STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
}


class IncrementalDecoder:
    """逐 token 增量解码：整段重新 decode 后取新后缀，避免 BPE 多字节切分错位。"""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.text = ""

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        full = self.tokenizer.decode(
            self.ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if full.endswith("\ufffd"):
            return ""  # 半个 UTF-8 字符，等下一个 token 补齐
        delta = full[len(self.text):]
        self.text = full
        return delta


class ExecutorServer:
    def __init__(
        self,
        core: ModelCore,
        sched: Scheduler,
        model_name: str,
        host: str = "0.0.0.0",
        port: int = 8081,
        stop_strings: tuple[str, ...] = (),
        profile: str = "custom",
    ) -> None:
        self.core = core
        self.sched = sched
        self.model_name = model_name
        self.profile = profile
        self.host = host
        self.port = port
        self.stop_strings = stop_strings
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._httpd: ThreadingHTTPServer | None = None
        self.bench_lock = threading.Lock()

    # ---- 生命周期 ----
    def start(self, background: bool = True) -> None:
        self._thread = threading.Thread(target=self.sched.run, args=(self._stop,), daemon=True)
        self._thread.start()
        self._httpd = _EngineHTTPServer((self.host, self.port), self)
        if background:
            threading.Thread(target=self._httpd.serve_forever, daemon=True).start()
        else:
            self._httpd.serve_forever()

    def stop(self) -> None:
        self._stop.set()
        if self._httpd is not None:
            self._httpd.shutdown()

    # ---- 业务 ----
    def encode_prompt(self, messages: list[dict]) -> list[int]:
        tok = self.core.tokenizer
        try:
            text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return tok(text, add_special_tokens=False)["input_ids"]

    def submit(self, prompt_ids: list[int], max_tokens: int, temperature: float,
               domain: str = "default", request_id: str | None = None):
        req_id = request_id or ("req-" + uuid.uuid4().hex[:12])
        return self.sched.submit(req_id, prompt_ids, max_tokens=max_tokens,
                                 temperature=temperature, domain=domain)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "llmgo-engine/0.2"

    def log_message(self, fmt, *args):  # 静默访问日志（压测时噪声太大）
        pass

    # ---- 工具 ----
    @property
    def app(self) -> ExecutorServer:
        return self.server.app  # type: ignore[attr-defined]

    def _json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict | None:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            return json.loads(raw or b"{}")
        except json.JSONDecodeError:
            return None

    def _static(self, filename: str, content_type: str) -> None:
        file = _WEB_DIR / filename
        try:
            data = file.read_bytes()
        except OSError:
            self._json({"error": f"missing web asset: {filename}"}, 404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    # ---- 路由 ----
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path in _STATIC:
            self._static(*_STATIC[path])
            return
        if path in ("/healthz", "/health"):  # /health 供 Go 网关的 healthz 探测复用
            s = self.app.sched.summary()
            self._json({
                "status": "ok", "upstream": "engine", "kv": s["kv"],
                "queue": s["queue"], "model": self.app.model_name,
                "profile": self.app.profile,
                "budget": s["budget"], "prefix_cache": s["prefix_cache"],
                "prefix_attention": self.app.core.config.prefix_attention,
                "backend": self.app.core.config.backend,
                "kv_cache_dtype": self.app.core.config.kv_cache_dtype,
                "cuda_graph": self.app.core.config.cuda_graph,
            })
        elif path == "/v1/models":
            self._json({"object": "list", "data": [{
                "id": self.app.model_name, "object": "model", "owned_by": "llmgo-engine",
            }]})
        elif path == "/metrics":
            summary = self.app.sched.summary()
            summary["engine"] = {
                "model": self.app.model_name,
                "profile": self.app.profile,
                "prefix_attention": self.app.core.config.prefix_attention,
                "backend": self.app.core.config.backend,
                "kv_cache_dtype": self.app.core.config.kv_cache_dtype,
                "cuda_graph": self.app.core.config.cuda_graph,
            }
            self._json(summary)
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?")[0]
        if path == "/api/bench":
            body = self._read_json()
            if body is None:
                self._json({"error": "invalid json"}, 400)
                return
            if not self.app.bench_lock.acquire(blocking=False):
                self._json({"error": "benchmark already running"}, 409)
                return
            try:
                result = run_bench(self.app.port, body)
                self._json(result)
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"benchmark failed: {exc}"}, 500)
            finally:
                self.app.bench_lock.release()
            return
        if path == "/api/cache/clear":
            try:
                cleared = self.app.core.clear_prefix_cache()
            except Exception as exc:  # noqa: BLE001
                self._json({"error": str(exc)}, 400)
                return
            s = self.app.sched.summary()
            self._json({"cleared_pages": cleared, "kv": s["kv"],
                        "prefix_cache": s["prefix_cache"]})
            return
        if path not in ("/v1/chat/completions", "/v1/completions"):
            self._json({"error": "not found"}, 404)
            return
        body = self._read_json()
        if body is None:
            self._json({"error": {"message": "invalid json"}}, 400)
            return
        try:
            if path == "/v1/chat/completions":
                prompt_ids = self.app.encode_prompt(body.get("messages") or [])
            else:
                prompt_ids = self.app.core.tokenizer(
                    body.get("prompt") or "", add_special_tokens=False
                )["input_ids"]
        except Exception as exc:  # 模板/分词失败要还给客户端，不要静默 500
            self._json({"error": {"message": f"prompt encode failed: {exc}"}}, 400)
            return
        if not prompt_ids:
            self._json({"error": {"message": "empty prompt"}}, 400)
            return

        max_tokens = int(body.get("max_tokens") or 256)
        temperature = float(body.get("temperature") if body.get("temperature") is not None else 0.0)
        stream = bool(body.get("stream"))
        domain = self.headers.get("X-Cache-Domain", "default")
        request_id = self.headers.get("X-Request-ID") or self.headers.get("X-Request-Id")
        req = self.app.submit(prompt_ids, max_tokens, temperature, domain=domain,
                              request_id=request_id)

        if stream:
            self._stream_sse(req, prompt_ids, is_chat=path.startswith("/v1/chat"))
        else:
            self._complete_json(req, prompt_ids, is_chat=path.startswith("/v1/chat"))

    # ---- 非流式 ----
    def _complete_json(self, req, prompt_ids: list[int], is_chat: bool) -> None:
        dec = IncrementalDecoder(self.app.core.tokenizer)
        text = ""
        while True:
            try:
                ev = req.events.get(timeout=600)
            except queue.Empty:
                self.app.sched.cancel(req.req_id)
                self._json({"error": {"message": "timeout"}}, 504)
                return
            if ev["type"] == "token":
                text += dec.push(ev["id"])
            else:
                reason = ev["finish_reason"]
                usage = {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": ev["out_tokens"],
                    "total_tokens": len(prompt_ids) + ev["out_tokens"],
                }
                if is_chat:
                    self._json({
                        "id": req.req_id, "object": "chat.completion",
                        "created": int(time.time()), "model": self.app.model_name,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                     "finish_reason": reason}],
                        "usage": usage,
                    })
                else:
                    self._json({
                        "id": req.req_id, "object": "text_completion",
                        "created": int(time.time()), "model": self.app.model_name,
                        "choices": [{"index": 0, "text": text, "finish_reason": reason}],
                        "usage": usage,
                    })
                return

    # ---- 流式 ----
    def _stream_sse(self, req, prompt_ids: list[int], is_chat: bool) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        dec = IncrementalDecoder(self.app.core.tokenizer)

        def send(obj) -> bool:
            data = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
            try:
                self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError):
                return False

        if is_chat:
            first = {"id": req.req_id, "object": "chat.completion.chunk",
                     "created": int(time.time()), "model": self.app.model_name,
                     "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
        else:
            first = {"id": req.req_id, "object": "text_completion",
                     "created": int(time.time()), "model": self.app.model_name,
                     "choices": [{"index": 0, "text": "", "finish_reason": None}]}
        if not send(first):
            self.app.sched.cancel(req.req_id)
            return

        while True:
            try:
                ev = req.events.get(timeout=600)
            except queue.Empty:
                self.app.sched.cancel(req.req_id)
                return
            if ev["type"] == "token":
                delta = dec.push(ev["id"])
                if not delta:
                    continue
                if is_chat:
                    chunk = {"id": req.req_id, "object": "chat.completion.chunk",
                             "created": int(time.time()), "model": self.app.model_name,
                             "choices": [{"index": 0, "delta": {"content": delta},
                                          "finish_reason": None}]}
                else:
                    chunk = {"id": req.req_id, "object": "text_completion",
                             "created": int(time.time()), "model": self.app.model_name,
                             "choices": [{"index": 0, "text": delta, "finish_reason": None}]}
                if not send(chunk):
                    self.app.sched.cancel(req.req_id)
                    return
            else:
                choice = {"index": 0, "finish_reason": ev["finish_reason"]}
                if is_chat:
                    choice["delta"] = {}
                else:
                    choice["text"] = ""
                tail = {"id": req.req_id,
                        "object": "chat.completion.chunk" if is_chat else "text_completion",
                        "created": int(time.time()), "model": self.app.model_name,
                        "choices": [choice],
                        "usage": {"prompt_tokens": len(prompt_ids),
                                  "completion_tokens": ev["out_tokens"],
                                  "total_tokens": len(prompt_ids) + ev["out_tokens"]}}
                send(tail)
                send("[DONE]")
                return


class _EngineHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr: tuple[str, int], app: ExecutorServer) -> None:
        super().__init__(addr, _Handler)
        self.app = app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen3-0.6B")
    ap.add_argument("--model-name", default="qwen3-0.6b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16", choices=list(_DTYPE))
    ap.add_argument("--page-size", type=int, default=256)
    ap.add_argument("--num-pages", type=int, default=256)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-batch-size", type=int, default=8)
    ap.add_argument("--reserve-pages", type=int, default=1)
    # 默认 optimized（fixed512 分块调度 + LRU 前缀缓存 + padded attention）；
    # --profile baseline 切换到 M1 基线（naive + 无前缀缓存）。
    ap.add_argument("--profile", default="optimized", choices=sorted(PROFILES))
    ap.add_argument("--schedule", default=None, choices=["naive", "fixed", "adaptive"])
    ap.add_argument("--step-cap", type=int, default=None)
    ap.add_argument("--chunk-cap", type=int, default=None)
    ap.add_argument("--prefill-budget", type=int, default=None)
    ap.add_argument("--itl-target", type=float, default=0.05)
    ap.add_argument("--itl-window", type=float, default=0.5)
    ap.add_argument("--itl-min-samples", type=int, default=32)
    ap.add_argument("--prefix-attention", default=None, choices=["padded", "split"])
    ap.add_argument("--prefix-cache", default=None,
                    choices=["off", "lru", "fifo", "cost"])
    ap.add_argument("--backend", default=None,
                    choices=["torch", "flashinfer", "flashkernels"])
    ap.add_argument("--kv-cache-dtype", default=None,
                    choices=["bf16", "fp8_e4m3fn"])
    ap.add_argument("--cuda-graph", default=None, choices=["off", "decode"])
    ap.add_argument("--queue-policy", default=None, choices=["fifo", "shortest"])
    ap.add_argument("--max-preemptions", type=int, default=None)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8081)
    args = ap.parse_args()

    settings = resolve_profile(args.profile, {
        "schedule": args.schedule,
        "step_cap": args.step_cap,
        "chunk_cap": args.chunk_cap,
        "prefill_budget": args.prefill_budget,
        "prefix_attention": args.prefix_attention,
        "prefix_cache": args.prefix_cache,
        "backend": args.backend,
        "kv_cache_dtype": args.kv_cache_dtype,
        "cuda_graph": args.cuda_graph,
        "queue_policy": args.queue_policy,
        "max_preemptions": args.max_preemptions,
    })
    cfg = EngineConfig(model_path=args.model, device=args.device, dtype=_DTYPE[args.dtype],
                       page_size=args.page_size, num_pages=args.num_pages,
                       max_model_len=args.max_model_len,
                       prefix_attention=settings["prefix_attention"],
                       prefix_cache=settings["prefix_cache"],
                       backend=settings["backend"],
                       kv_cache_dtype=settings["kv_cache_dtype"],
                       cuda_graph=settings["cuda_graph"])
    try:
        core = ModelCore(cfg)
    except BackendUnavailable as exc:
        print(f"[engine] 后端不可用: {exc}", flush=True)
        raise SystemExit(2)
    tok = core.tokenizer
    stop_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    for text in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(text)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(tid)
    sched = Scheduler(
        core, max_batch_size=args.max_batch_size,
        reserve_pages=args.reserve_pages,
        max_model_len=args.max_model_len, stop_token_ids=stop_ids,
        schedule=settings["schedule"], step_cap=settings["step_cap"],
        chunk_cap=settings["chunk_cap"], prefill_budget=settings["prefill_budget"],
        itl_target=args.itl_target, itl_window=args.itl_window,
        itl_min_samples=args.itl_min_samples, queue_policy=settings["queue_policy"],
        max_preemptions=settings["max_preemptions"],
    )
    app = ExecutorServer(core, sched, model_name=args.model_name,
                         host=args.host, port=args.port, profile=args.profile)

    app._httpd = _EngineHTTPServer((args.host, args.port), app)
    threading.Thread(target=sched.run, args=(app._stop,), daemon=True).start()
    print(f"[engine] listening on http://{args.host}:{args.port}  "
          f"model={args.model} profile={args.profile} "
          f"pages={args.num_pages}x{args.page_size} "
          f"batch<={args.max_batch_size} schedule={settings['schedule']} "
          f"prefix_attn={settings['prefix_attention']} "
          f"prefix_cache={settings['prefix_cache']} "
          f"queue_policy={settings['queue_policy']} "
          f"backend={settings['backend']} kv_cache_dtype={settings['kv_cache_dtype']} "
          f"cuda_graph={settings['cuda_graph']}", flush=True)
    try:
        app._httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app._stop.set()
        app._httpd.shutdown()


if __name__ == "__main__":
    main()
