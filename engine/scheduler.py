"""连续批调度器（M1：朴素连续批 + 容量感知准入 + 取消回收 + 指标）。

调度粒度是"步"（iteration level）：
  · 有空闲页且 batch 未满 → 准入一条 WAITING 请求并整段 prefill（每步最多 1 条）
  · 否则 → 对全部 RUNNING 序列做一次批量 decode（每条 1 token）
prefill 与 decode 不在同一步混跑——这条"朴素"边界正是 M3 要用 token 预算
和 chunked prefill 打破的地方，消融对照才有意义。

所有状态迁移只在本线程发生；HTTP 线程只做 submit / cancel / 读事件队列。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

from .batch import Request, RequestMetrics, RequestState
from .cache import KVPoolExhausted, SequenceKV


class EngineCoreProtocol(Protocol):
    """执行内核的窄接口；logits 只需支持 argmax 与下标访问（便于 CPU 假内核单测）。"""

    def new_seq(self) -> SequenceKV: ...
    def prefill(self, seq: SequenceKV, ids: list[int]) -> Any: ...
    def decode(self, seqs: list[SequenceKV], tokens: list[int]) -> Any: ...
    @property
    def num_free_pages(self) -> int: ...
    @property
    def num_total_pages(self) -> int: ...
    def pages_needed(self, num_tokens: int) -> int: ...


@dataclass
class StepStats:
    prefill: int = 0
    decode: int = 0
    finished: int = 0
    free_pages: int = 0

    @property
    def total(self) -> int:
        return self.prefill + self.decode


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = min(len(v) - 1, max(0, int(round(p / 100.0 * (len(v) - 1)))))
    return v[k]


class Scheduler:
    def __init__(
        self,
        core: EngineCoreProtocol,
        max_batch_size: int = 8,
        reserve_pages: int = 1,
        max_model_len: int = 4096,
        stop_token_ids: set[int] | frozenset[int] = frozenset(),
        prefill_quota: int = 1,
        history_size: int = 2000,
        clock=time.perf_counter,
    ) -> None:
        self.core = core
        self.max_batch_size = max_batch_size
        self.reserve_pages = reserve_pages  # 给运行中序列的页增长留的余量
        self.max_model_len = max_model_len
        self.stop_token_ids = frozenset(stop_token_ids)
        self.prefill_quota = prefill_quota
        self.clock = clock

        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.by_id: dict[str, Request] = {}
        self.history: deque[RequestMetrics] = deque(maxlen=history_size)
        self._cancelled: set[str] = set()

        self.started_at = clock()
        self.num_admitted = 0
        self.num_finished = 0
        self.num_aborted = 0
        self.steps_prefill = 0
        self.steps_decode = 0
        self.kv_exhausted_events = 0

    # ---------------- 对外接口 ----------------
    def submit(
        self,
        req_id: str,
        prompt_ids: list[int],
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> Request:
        req = Request(
            req_id=req_id,
            prompt_ids=list(prompt_ids),
            max_tokens=max(1, max_tokens),
            temperature=temperature,
            stop_token_ids=self.stop_token_ids,
            metrics=RequestMetrics(arrived_at=self.clock()),
        )
        self.waiting.append(req)
        self.by_id[req_id] = req
        return req

    def cancel(self, req_id: str) -> bool:
        req = self.by_id.get(req_id)
        if req is None:
            return False
        if req.state == RequestState.WAITING:
            try:
                self.waiting.remove(req)
            except ValueError:
                pass
            self._abort(req, "cancelled")
        elif req.state == RequestState.RUNNING:
            self._cancelled.add(req_id)
        return True

    def step(self) -> StepStats:
        now = self.clock()
        self._reap_cancelled()

        admitted = 0
        while (
            self.waiting
            and admitted < self.prefill_quota
            and len(self.running) < self.max_batch_size
        ):
            req = self.waiting[0]
            if req.num_prompt_tokens + req.max_tokens > self.max_model_len:
                self.waiting.popleft()
                self._abort(req, "too_long")
                continue
            need = self.core.pages_needed(req.num_prompt_tokens)
            # 池空闲时（没有运行中序列）不必为 decode 增长留余量
            reserve = self.reserve_pages if self.running else 0
            if self.core.num_free_pages < need + reserve:
                break  # 页不够：留队等回收（M3 起由额度对账细化）
            self.waiting.popleft()
            self._prefill(req, now)
            admitted += 1

        if admitted:
            self.steps_prefill += 1
            return StepStats(prefill=admitted, free_pages=self.core.num_free_pages)

        n = self._decode(now)
        if n:
            self.steps_decode += 1
        return StepStats(decode=n, free_pages=self.core.num_free_pages)

    def run(self, stop: "object", idle_sleep: float = 0.002) -> None:
        """引擎主循环；stop 是 threading.Event。"""
        while not stop.is_set():
            st = self.step()
            if st.total == 0:
                time.sleep(idle_sleep)

    # ---------------- 内部 ----------------
    def _prefill(self, req: Request, now: float) -> None:
        seq = self.core.new_seq()
        req.seq = seq
        try:
            logits = self.core.prefill(seq, req.prompt_ids)
        except KVPoolExhausted:
            seq.release()
            req.seq = None
            self._abort(req, "kv_exhausted")
            return
        req.state = RequestState.RUNNING
        req.metrics.admitted_at = self.clock()
        self.running.append(req)
        self.num_admitted += 1
        self._emit(req, logits, self.clock())

    def _decode(self, now: float) -> int:
        if not self.running:
            return 0
        reqs: list[Request] = []
        grow_needed = 0
        free = self.core.num_free_pages
        for req in list(self.running):
            seq = req.seq
            assert seq is not None
            grows = self.core.pages_needed(seq.num_tokens + 1) > len(seq.block_table)
            if grows:
                if grow_needed >= free:  # 池里不够这条序列再开一页
                    self.kv_exhausted_events += 1
                    self._finish(req, "kv_exhausted", aborted=True)
                    continue
                grow_needed += 1
            reqs.append(req)
        if not reqs:
            return 0

        logits = self.core.decode([r.seq for r in reqs], [r.next_token for r in reqs])
        for i, req in enumerate(reqs):
            self._emit(req, logits[i], self.clock())
        return len(reqs)

    def _emit(self, req: Request, logits: Any, now: float) -> None:
        tok = self._sample(logits, req.temperature)
        if not req.metrics.first_token_at:
            req.metrics.first_token_at = now
        req.emit_token(tok, now)
        reason = self._stop_reason(req, tok)
        if reason:
            self._finish(req, reason)
        else:
            req.next_token = tok

    def _stop_reason(self, req: Request, tok: int) -> str | None:
        if tok in req.stop_token_ids:
            return "stop"
        if len(req.out_ids) >= req.max_tokens:
            return "length"
        if req.seq is not None and req.seq.num_tokens >= self.max_model_len:
            return "length"
        return None

    @staticmethod
    def _sample(logits: Any, temperature: float) -> int:
        if temperature <= 0:
            return int(logits.argmax(-1))
        import torch  # 采样路径才需要 torch，纯贪心单测可在无 torch 环境跑

        probs = torch.softmax(logits.float() / temperature, dim=-1)
        return int(torch.multinomial(probs, 1))

    def _finish(self, req: Request, reason: str, aborted: bool = False) -> None:
        req.state = RequestState.ABORTED if aborted else RequestState.FINISHED
        if req.seq is not None:
            req.seq.release()
            req.seq = None
        req.metrics.finished_at = self.clock()
        req.metrics.finish_reason = reason
        req.emit_done(reason)
        if req in self.running:
            self.running.remove(req)
        self.history.append(req.metrics)
        if aborted:
            self.num_aborted += 1
        else:
            self.num_finished += 1

    def _abort(self, req: Request, reason: str) -> None:
        req.state = RequestState.ABORTED
        if req.seq is not None:
            req.seq.release()
            req.seq = None
        req.metrics.finished_at = self.clock()
        req.metrics.finish_reason = reason
        req.emit_done(reason)
        self.history.append(req.metrics)
        self.num_aborted += 1

    def _reap_cancelled(self) -> None:
        if not self._cancelled:
            return
        for req in list(self.running):
            if req.req_id in self._cancelled:
                self._finish(req, "cancelled", aborted=True)
        self._cancelled.clear()

    # ---------------- 指标 ----------------
    def summary(self) -> dict:
        done = [m for m in self.history if m.finish_reason in ("stop", "length")]
        ttfts = [m.ttft for m in done]
        itls = [x for m in done for x in m.itl]
        e2es = [m.latency for m in done]
        elapsed = max(1e-9, self.clock() - self.started_at)
        return {
            "queue": {"waiting": len(self.waiting), "running": len(self.running)},
            "kv": {
                "free_pages": self.core.num_free_pages,
                "total_pages": self.core.num_total_pages,
            },
            "requests": {
                "admitted": self.num_admitted,
                "finished": self.num_finished,
                "aborted": self.num_aborted,
                "kv_exhausted": self.kv_exhausted_events,
            },
            "steps": {"prefill": self.steps_prefill, "decode": self.steps_decode},
            "latency": {
                "ttft_p50": _pct(ttfts, 50),
                "ttft_p95": _pct(ttfts, 95),
                "ttft_p99": _pct(ttfts, 99),
                "itl_p50": _pct(itls, 50),
                "itl_p95": _pct(itls, 95),
                "itl_p99": _pct(itls, 99),
                "e2e_p95": _pct(e2es, 95),
            },
            "throughput": {
                "output_tokens": sum(m.output_tokens for m in done),
                "output_tokens_per_sec": sum(m.output_tokens for m in done) / elapsed,
                "requests_per_sec": len(done) / elapsed,
            },
        }
