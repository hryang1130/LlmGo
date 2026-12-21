"""M1.5 SSE 契约与压测统计口径测试。"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from experiment.M1 import bench


def _timed(events):
    return [(t, line.encode("utf-8")) for t, line in events]


def test_parse_sse_skips_role_and_empty_frames_for_ttft():
    events = [
        (1.005, 'data: {"choices":[{"delta":{"role":"assistant"}}]}'),
        (1.010, 'data: {"choices":[{"text":"","finish_reason":null}]}'),
        (1.080, 'data: {"choices":[{"text":"hello"}]}'),
        (1.140, 'data: {"choices":[{"text":" world"}]}'),
        (1.150, 'data: {"choices":[{"text":"","finish_reason":"length"}],"usage":{"prompt_tokens":7,"completion_tokens":2}}'),
        (1.151, "data: [DONE]"),
    ]
    parsed = bench.parse_sse_timed(_timed(events), t_send=1.0)
    assert parsed["ttft"] == pytest.approx(0.080)
    assert parsed["frames"] == 2
    assert parsed["completion_tokens"] == 2
    assert parsed["prompt_tokens"] == 7
    assert parsed["finish_reason"] == "length"
    assert parsed["done"] is True


def test_parse_sse_merged_frame_uses_usage_tokens():
    events = [
        (1.020, 'data: {"choices":[{"text":"a b c"}]}'),
        (1.021, 'data: {"choices":[{"text":"","finish_reason":"stop"}],"usage":{"completion_tokens":3}}'),
        (1.022, "data: [DONE]"),
    ]
    parsed = bench.parse_sse_timed(_timed(events), t_send=1.0)
    assert parsed["frames"] == 1
    assert parsed["completion_tokens"] == 3
    assert parsed["done"] and parsed["finish_reason"] == "stop"


def test_summarize_goodput_doc_example():
    records = [
        bench.Record(idx=0, prompt_tokens_est=64, ok=True, ttft=0.1, tpot=0.02,
                     tpot_valid=True, tokens=4, frames=4, e2e=0.2),
        bench.Record(idx=1, prompt_tokens_est=64, ok=True, ttft=0.2, tpot=0.03,
                     tpot_valid=True, tokens=4, frames=4, e2e=0.3),
        bench.Record(idx=2, prompt_tokens_est=64, ok=False, status="timeout",
                     error="timeout"),
        bench.Record(idx=3, prompt_tokens_est=64, ok=True, ttft=0.1, tpot=0.09,
                     tpot_valid=True, tokens=4, frames=4, e2e=0.4),
        bench.Record(idx=4, prompt_tokens_est=64, ok=False, status="http_error",
                     error="HTTP 429"),
    ]
    summary = bench.summarize(records, wall_sec=10.0, ttft_slo=0.5, tpot_slo=0.05)
    assert summary["requests"] == {
        "total": 5, "ok": 3, "failed": 2, "good": 2, "single_token": 0,
    }
    assert summary["throughput"]["goodput_req_per_sec"] == pytest.approx(0.2)
    assert summary["errors"]["timeout"] == 1 and summary["errors"]["http_error"] == 1


def test_summarize_rejects_single_token_and_missing_terminal():
    records = [
        bench.Record(idx=0, prompt_tokens_est=16, ok=True, ttft=0.05, tokens=1,
                     frames=1, tpot_valid=False, finish_reason="length",
                     done_received=True),
        bench.Record(idx=1, prompt_tokens_est=16, ok=False, status="missing_done",
                     error="missing [DONE]"),
        bench.Record(idx=2, prompt_tokens_est=16, ok=False, status="missing_finish_reason",
                     error="missing finish_reason"),
    ]
    summary = bench.summarize(records, wall_sec=1.0, ttft_slo=0.5, tpot_slo=0.05)
    assert summary["requests"]["good"] == 0
    assert summary["requests"]["single_token"] == 1
    assert summary["requests"]["failed"] == 2


def test_load_trace_prompt_ref(tmp_path):
    (tmp_path / "p.txt").write_text("hello prompt", encoding="utf8")
    trace = tmp_path / "trace.jsonl"
    trace.write_text(json.dumps({
        "id": "r1", "at_ms": 10, "prompt_ref": "p.txt", "input_tokens": 8,
        "max_tokens": 4, "class": "short",
    }) + "\n", encoding="utf8")
    items = bench.load_trace(str(trace))
    assert len(items) == 1
    assert items[0]["prompt"] == "hello prompt"
    assert items[0]["at_ms"] == 10 and items[0]["max_tokens"] == 4


class _FakeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    mode = "normal"

    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        prompt = str(body.get("prompt", ""))
        if prompt.startswith("SLOW"):
            time.sleep(0.3)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def send(obj):
            data = obj if isinstance(obj, str) else json.dumps(obj)
            self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
            self.wfile.flush()

        if prompt.startswith("BROKEN"):
            send({"choices": [{"text": "partial"}]})
            return  # 无 finish_reason / [DONE]，直接断流
        send({"choices": [{"text": "", "finish_reason": None}]})  # 空首帧
        send({"choices": [{"text": "ok"}]})
        send({"choices": [{"text": "", "finish_reason": "length"}],
              "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
        send("[DONE]")


@pytest.fixture()
def fake_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeHandler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv.server_address[1]
    srv.shutdown()
    srv.server_close()


def test_post_stream_normal_and_empty_first_frame(fake_server):
    rec = bench._post_stream(
        "127.0.0.1", fake_server, {"prompt": "NORMAL", "max_tokens": 1, "stream": True},
        timeout=2.0,
    )
    assert rec.ok is True
    assert rec.ttft > 0.0
    assert rec.frames == 1 and rec.tokens == 1
    assert rec.prompt_tokens == 3 and rec.finish_reason == "length"
    assert rec.done_received is True


def test_post_stream_missing_done_is_failure(fake_server):
    rec = bench._post_stream(
        "127.0.0.1", fake_server, {"prompt": "BROKEN", "max_tokens": 1, "stream": True},
        timeout=2.0,
    )
    assert rec.ok is False
    assert rec.status == "missing_done"
    assert rec.finish_reason == ""


def test_post_stream_timeout(fake_server):
    rec = bench._post_stream(
        "127.0.0.1", fake_server, {"prompt": "SLOW", "max_tokens": 1, "stream": True},
        timeout=0.05,
    )
    assert rec.ok is False
    assert rec.status == "timeout"
