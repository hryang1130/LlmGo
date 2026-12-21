"""连续批调度器（M1 朴素模式 + M3 固定/自适应 token 预算）。

调度粒度是"步"（iteration level）：
  · naive：保留 M1 行为。有空闲页且 batch 未满时准入整段 prefill（每步最多
    prefill_quota 条），否则对全部 RUNNING 序列做批量 decode；prefill 与
    decode 不在同一步混跑。
  · fixed / adaptive：一步内先推进 Decode batch，再用本轮 token 预算做 chunked
    prefill。步预算 P_budget = min(P_cap, max(0, step_cap - Decode token 数))，
    没有 Decode 时可用满 step_cap；单次 prefill 消费不超过 chunk_cap。请求状态
    沿 WAITING → PREFILLING → RUNNING 推进，prefill_cursor 记录已写入的输入长度。
    准入按 "空闲页 - 已预留未分配页 - 下一步 Decode 跨页增长" 核对，预留随实际
    分配逐块冲销。adaptive 每 itl_window 统计引擎侧 ITL P95 调整 P_cap。

所有状态迁移只在本线程发生；HTTP 线程只做 submit / cancel / 读事件队列。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Protocol

from .batch import Request, RequestMetrics, RequestState
from .cache import KVPoolExhausted, SequenceKV

MIN_PREFILL_BUDGET = 128
MAX_PREFILL_BUDGET = 2048


class EngineCoreProtocol(Protocol):
    """执行内核的窄接口；logits 只需支持 argmax 与下标访问（便于 CPU 假内核单测）。"""

    def new_seq(self) -> SequenceKV: ...
    def prefill(self, seq: SequenceKV, ids: list[int]) -> Any: ...
    def prefill_chunk(self, seq: SequenceKV, ids: list[int], *, is_last: bool = True) -> Any: ...
    def decode(self, seqs: list[SequenceKV], tokens: list[int]) -> Any: ...
    @property
    def num_free_pages(self) -> int: ...
    @property
    def num_total_pages(self) -> int: ...
    def pages_needed(self, num_tokens: int) -> int: ...


@dataclass
class StepStats:
    prefill: int = 0          # 本轮推进 prefill 的请求/块数（每请求每步最多 1 块）
    decode: int = 0           # 本轮 decode 的序列数
    finished: int = 0
    free_pages: int = 0
    prefill_tokens: int = 0
    prefill_chunks: int = 0
    decode_tokens: int = 0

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
        schedule: str = "naive",
        step_cap: int = 2048,
        chunk_cap: int = 512,
        prefill_budget: int = 512,
        itl_target: float = 0.05,
        itl_window: float = 0.5,
        itl_min_samples: int = 32,
        starvation_ms: float = 2000.0,
        starvation_tokens: int = 128,
    ) -> None:
        if schedule not in ("naive", "fixed", "adaptive"):
            raise ValueError(f"未知调度策略: {schedule}")
        if step_cap <= 0 or chunk_cap <= 0:
            raise ValueError("step_cap 和 chunk_cap 必须为正")
        if schedule != "naive":
            if not (MIN_PREFILL_BUDGET <= prefill_budget <= MAX_PREFILL_BUDGET):
                raise ValueError(
                    f"prefill_budget 需在 {MIN_PREFILL_BUDGET}..{MAX_PREFILL_BUDGET} 内"
                )
            if chunk_cap > step_cap:
                raise ValueError("chunk_cap 不能大于 step_cap")
            if step_cap < max_batch_size + MIN_PREFILL_BUDGET:
                raise ValueError("step_cap 需 >= max_batch_size + 128")
            if itl_window <= 0 or itl_min_samples <= 0:
                raise ValueError("itl_window 和 itl_min_samples 必须为正")
            if starvation_ms < 0 or starvation_tokens <= 0:
                raise ValueError("starvation_ms 需 >= 0 且 starvation_tokens 需为正")

        self.core = core
        self.max_batch_size = max_batch_size
        self.reserve_pages = reserve_pages  # 给运行中序列的页增长留的余量（naive 用）
        self.max_model_len = max_model_len
        self.stop_token_ids = frozenset(stop_token_ids)
        self.prefill_quota = prefill_quota
        self.clock = clock

        self.schedule = schedule
        self.step_cap = step_cap
        self.chunk_cap = chunk_cap
        self.prefill_budget = prefill_budget
        self.itl_target = itl_target
        self.itl_window = itl_window
        self.itl_min_samples = itl_min_samples
        self.starvation_s = starvation_ms / 1000.0
        self.starvation_tokens = starvation_tokens

        self.waiting: deque[Request] = deque()
        self.prefilling: list[Request] = []
        self.running: list[Request] = []
        self.by_id: dict[str, Request] = {}
        self.history: deque[RequestMetrics] = deque(maxlen=history_size)
        self._cancelled: set[str] = set()
        self.reserved: dict[str, int] = {}  # req_id -> 已承诺但尚未分配的页数

        self.started_at = clock()
        self.num_admitted = 0
        self.num_finished = 0
        self.num_aborted = 0
        self.steps_prefill = 0
        self.steps_decode = 0
        self.kv_exhausted_events = 0
        self.num_prefill_chunks = 0
        self.num_prefill_tokens = 0
        self.budget_updates = 0
        self._window_start = self.started_at
        self._window_itl: list[float] = []
        self._recovery_windows = 0

    # ---------------- 对外接口 ----------------
    def submit(
        self,
        req_id: str,
        prompt_ids: list[int],
        max_tokens: int = 128,
        temperature: float = 0.0,
        domain: str = "default",
    ) -> Request:
        req = Request(
            req_id=req_id,
            prompt_ids=list(prompt_ids),
            max_tokens=max(1, max_tokens),
            temperature=temperature,
            domain=domain,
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
        elif req.state in (RequestState.PREFILLING, RequestState.RUNNING):
            self._cancelled.add(req_id)
        return True

    def step(self) -> StepStats:
        if self.schedule == "naive":
            return self._step_naive()
        return self._step_budgeted()

    def run(self, stop: "object", idle_sleep: float = 0.002) -> None:
        """引擎主循环；stop 是 threading.Event。"""
        while not stop.is_set():
            st = self.step()
            if st.total == 0:
                time.sleep(idle_sleep)

    # ---------------- 朴素连续批（M1 基线） ----------------
    def _step_naive(self) -> StepStats:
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
            if self._available_pages() < need + reserve:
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
        return StepStats(decode=n, decode_tokens=n, free_pages=self.core.num_free_pages)

    def _prefill(self, req: Request, now: float) -> None:
        seq = self.core.new_seq()
        req.seq = seq
        prefix_len = self._attach_prefix(seq, req)
        ids = req.prompt_ids[prefix_len:]
        try:
            if hasattr(self.core, "attach_prefix"):
                logits = self.core.prefill(seq, ids, domain=req.domain)
            else:
                logits = self.core.prefill(seq, ids)
        except KVPoolExhausted:
            seq.release()
            req.seq = None
            self._abort(req, "kv_exhausted")
            return
        req.prefill_cursor = len(req.prompt_ids)
        req.state = RequestState.RUNNING
        req.metrics.admitted_at = self.clock()
        self.running.append(req)
        self.num_admitted += 1
        self._emit(req, logits, self.clock())

    # ---------------- 固定/自适应预算 + chunked prefill（M3） ----------------
    def _step_budgeted(self) -> StepStats:
        now = self.clock()
        finished_before = self.num_finished + self.num_aborted
        self._reap_cancelled()
        self._update_adaptive_budget(now)

        stats = StepStats()

        # 1) Decode 优先：预留页之外的可用页才允许跨页增长
        reserved = self._reserved_total()
        decode_n = self._decode(now, reserved_pages=reserved)
        if decode_n:
            self.steps_decode += 1
            stats.decode = decode_n
            stats.decode_tokens = decode_n

        # 2) 本轮 prefill token 预算；没有 Decode 时可用满剩余步预算
        if decode_n == 0:
            p_budget = self.step_cap
        else:
            p_budget = min(self.prefill_budget, max(0, self.step_cap - decode_n))

        # 3) 分摊 chunked prefill
        if p_budget > 0 and (self.prefilling or self.waiting):
            self._prefill_budgeted(now, p_budget, stats)
            if stats.prefill:
                self.steps_prefill += 1

        stats.finished = self.num_finished + self.num_aborted - finished_before
        stats.free_pages = self.core.num_free_pages
        return stats

    def _prefill_budgeted(self, now: float, budget: int, stats: StepStats) -> None:
        served: set[str] = set()

        # 防饥饿：等待超过阈值的可放行请求先拿最多 starvation_tokens 个 token
        if budget > 0:
            starved = self._oldest_starved(now)
            if starved is not None:
                self._admit_waiting(starved)
                remaining = len(starved.prompt_ids) - starved.prefill_cursor
                take = min(remaining, budget, self.chunk_cap, self.starvation_tokens)
                if take > 0:
                    budget -= self._run_prefill_chunk(starved, take, stats)
                    served.add(starved.req_id)

        # 进行中的 PREFILLING 先按 FIFO 继续
        for req in list(self.prefilling):
            if budget <= 0:
                break
            if req.req_id in served or req.state is not RequestState.PREFILLING:
                continue
            remaining = len(req.prompt_ids) - req.prefill_cursor
            if remaining <= 0:
                continue
            take = min(remaining, budget, self.chunk_cap)
            budget -= self._run_prefill_chunk(req, take, stats)
            served.add(req.req_id)

        # 再用剩余预算从 WAITING 准入新请求（跳过暂时放不下的，继续看后面）
        if budget <= 0:
            return
        for req in list(self.waiting):
            if budget <= 0:
                break
            if req.num_prompt_tokens + req.max_tokens > self.max_model_len:
                self.waiting.remove(req)
                self._abort(req, "too_long")
                continue
            if not self._admittable(req):
                continue
            self._admit_waiting(req)
            remaining = len(req.prompt_ids) - req.prefill_cursor
            take = min(remaining, budget, self.chunk_cap)
            budget -= self._run_prefill_chunk(req, take, stats)

    def _run_prefill_chunk(self, req: Request, take: int, stats: StepStats) -> int:
        seq = req.seq
        assert seq is not None
        start = req.prefill_cursor
        ids = req.prompt_ids[start:start + take]
        is_last = start + take == len(req.prompt_ids)
        before_pages = len(seq.block_table)
        self.num_prefill_chunks += 1
        self.num_prefill_tokens += take
        stats.prefill += 1
        stats.prefill_chunks += 1
        stats.prefill_tokens += take
        try:
            logits = self.core.prefill_chunk(seq, ids, is_last=is_last)
        except KVPoolExhausted:
            self._finish(req, "kv_exhausted", aborted=True)
            return take
        allocated = len(seq.block_table) - before_pages
        if allocated:
            self._consume_reserved(req, allocated)
        req.prefill_cursor = start + take
        if is_last:
            assert logits is not None
            if req in self.prefilling:
                self.prefilling.remove(req)
            req.state = RequestState.RUNNING
            req.metrics.admitted_at = self.clock()
            self.running.append(req)
            self._emit(req, logits, self.clock())
        else:
            assert logits is None
        return take

    def _admit_waiting(self, req: Request) -> None:
        self.waiting.remove(req)
        req.state = RequestState.PREFILLING
        seq = self.core.new_seq()
        req.seq = seq
        prefix_len = self._attach_prefix(seq, req)
        req.prefill_cursor = prefix_len
        self.prefilling.append(req)
        pages = self.core.pages_needed(req.num_prompt_tokens) - self.core.pages_needed(prefix_len)
        if pages > 0:
            self.reserved[req.req_id] = pages
        self.num_admitted += 1

    def _oldest_starved(self, now: float) -> Request | None:
        for req in self.waiting:
            if now - req.metrics.arrived_at < self.starvation_s:
                continue
            if req.num_prompt_tokens + req.max_tokens > self.max_model_len:
                continue
            if self._admittable(req):
                return req
        return None

    def _admittable(self, req: Request) -> bool:
        if len(self.prefilling) + len(self.running) >= self.max_batch_size:
            return False
        need = self.core.pages_needed(req.num_prompt_tokens)
        available = (
            self._available_pages()
            - self._reserved_total()
            - self._next_decode_growth()
        )
        return available >= need

    def _next_decode_growth(self) -> int:
        growth = 0
        for req in self.running:
            seq = req.seq
            if seq is not None and self.core.pages_needed(seq.num_tokens + 1) > len(seq.block_table):
                growth += 1
        return growth

    def _reserved_total(self) -> int:
        return sum(self.reserved.values())

    def _consume_reserved(self, req: Request, pages: int) -> None:
        if pages <= 0:
            return
        left = self.reserved.get(req.req_id, 0) - pages
        if left > 0:
            self.reserved[req.req_id] = left
        else:
            self.reserved.pop(req.req_id, None)

    def _release_reservation(self, req: Request) -> None:
        self.reserved.pop(req.req_id, None)

    def _update_adaptive_budget(self, now: float) -> None:
        if self.schedule != "adaptive":
            return
        if self._window_start is None:
            self._window_start = now
            return
        if now - self._window_start < self.itl_window:
            return
        if len(self._window_itl) >= self.itl_min_samples:
            p95 = _pct(self._window_itl, 95)
            if p95 > self.itl_target:
                new_budget = max(MIN_PREFILL_BUDGET, self.prefill_budget // 2)
                if new_budget != self.prefill_budget:
                    self.prefill_budget = new_budget
                    self.budget_updates += 1
                self._recovery_windows = 0
            elif p95 < self.itl_target * 0.8:
                self._recovery_windows += 1
                if self._recovery_windows >= 3:
                    new_budget = min(MAX_PREFILL_BUDGET, self.prefill_budget + 128)
                    if new_budget != self.prefill_budget:
                        self.prefill_budget = new_budget
                        self.budget_updates += 1
                    self._recovery_windows = 0
            else:
                self._recovery_windows = 0
        # 样本不足：不累积恢复窗口
        self._window_start = now
        self._window_itl.clear()

    # ---------------- 内部公共逻辑 ----------------
    def _available_pages(self) -> int:
        avail = getattr(self.core, "num_available_pages", None)
        return int(avail) if avail is not None else self.core.num_free_pages

    def _attach_prefix(self, seq: SequenceKV, req: Request) -> int:
        fn = getattr(self.core, "attach_prefix", None)
        if fn is None:
            return 0
        matched = int(fn(seq, req.prompt_ids, domain=req.domain))
        req.metrics.prefix_tokens = matched
        return matched
    def _decode(self, now: float, reserved_pages: int = 0) -> int:
        if not self.running:
            return 0
        reqs: list[Request] = []
        grow_needed = 0
        free = max(0, self._available_pages() - reserved_pages)
        for req in list(self.running):
            seq = req.seq
            assert seq is not None
            grows = self.core.pages_needed(seq.num_tokens + 1) > len(seq.block_table)
            if grows:
                if grow_needed >= free:  # 可用页不够这条序列再开一页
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
        if self.schedule == "adaptive" and req.metrics.token_times:
            self._window_itl.append(now - req.metrics.token_times[-1])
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
        self._release_reservation(req)
        req.metrics.finished_at = self.clock()
        req.metrics.finish_reason = reason
        req.emit_done(reason)
        if req in self.running:
            self.running.remove(req)
        if req in self.prefilling:
            self.prefilling.remove(req)
        if req in self.waiting:
            self.waiting.remove(req)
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
        self._release_reservation(req)
        req.metrics.finished_at = self.clock()
        req.metrics.finish_reason = reason
        req.emit_done(reason)
        if req in self.prefilling:
            self.prefilling.remove(req)
        if req in self.running:
            self.running.remove(req)
        if req in self.waiting:
            self.waiting.remove(req)
        self.history.append(req.metrics)
        self.num_aborted += 1

    def _reap_cancelled(self) -> None:
        if not self._cancelled:
            return
        for req in [*self.running, *self.prefilling]:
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
            "queue": {
                "waiting": len(self.waiting),
                "prefilling": len(self.prefilling),
                "running": len(self.running),
            },
            "kv": {
                "free_pages": self.core.num_free_pages,
                "evictable_pages": getattr(self.core, "num_evictable_pages", 0),
                "available_pages": self._available_pages(),
                "total_pages": self.core.num_total_pages,
                "reserved_pages": self._reserved_total(),
            },
            "prefix_cache": (
                self.core.prefix_cache.summary()
                if getattr(self.core, "prefix_cache", None) is not None else None
            ),
            "budget": {
                "schedule": self.schedule,
                "prefill_budget": self.prefill_budget,
                "step_cap": self.step_cap,
                "chunk_cap": self.chunk_cap,
                "updates": self.budget_updates,
            },
            "requests": {
                "admitted": self.num_admitted,
                "finished": self.num_finished,
                "aborted": self.num_aborted,
                "kv_exhausted": self.kv_exhausted_events,
            },
            "steps": {
                "prefill": self.steps_prefill,
                "decode": self.steps_decode,
                "prefill_chunks": self.num_prefill_chunks,
                "prefill_tokens": self.num_prefill_tokens,
            },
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
