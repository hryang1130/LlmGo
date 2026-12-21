"""请求状态机与调度用的数据结构。

一个 Request 的生命周期：

    WAITING ──准入──▶ PREFILLING(1..N chunks) ──末块采样──▶ RUNNING ──decode N steps──▶ FINISHED
       │                    │                                    │
       └──取消──────────────┴──取消 / KV 页不足 / 长度上限──────┴──▶ ABORTED

naive 模式下 PREFILLING 与 RUNNING 合并为一步完成；M3 分块 prefill 时
prefill_cursor 记录已写入 KV 的输入 token 数。
所有状态迁移只在 Scheduler 线程里发生，HTTP 线程只读状态、消费事件队列。
"""

from __future__ import annotations

import queue
import time
from dataclasses import dataclass, field
from enum import Enum

from .cache import SequenceKV


class RequestState(str, Enum):
    WAITING = "waiting"
    PREFILLING = "prefilling"
    RUNNING = "running"
    FINISHED = "finished"
    ABORTED = "aborted"


@dataclass
class RequestMetrics:
    arrived_at: float
    admitted_at: float = 0.0
    first_token_at: float = 0.0
    finished_at: float = 0.0
    token_times: list[float] = field(default_factory=list)
    finish_reason: str = ""
    output_tokens: int = 0
    prefix_tokens: int = 0  # 命中前缀缓存复用的输入 token 数

    @property
    def ttft(self) -> float:
        if not self.first_token_at:
            return 0.0
        return self.first_token_at - self.arrived_at

    @property
    def itl(self) -> list[float]:
        return [b - a for a, b in zip(self.token_times, self.token_times[1:])]

    @property
    def latency(self) -> float:
        if not self.finished_at:
            return 0.0
        return self.finished_at - self.arrived_at

    def summary(self) -> dict:
        itl = self.itl
        return {
            "ttft": self.ttft,
            "itl_mean": (sum(itl) / len(itl)) if itl else 0.0,
            "e2e": self.latency,
            "output_tokens": self.output_tokens,
            "prefix_tokens": self.prefix_tokens,
            "finish_reason": self.finish_reason,
        }


@dataclass
class Request:
    req_id: str
    prompt_ids: list[int]
    max_tokens: int = 128
    temperature: float = 0.0
    domain: str = "default"  # 前缀缓存隔离域
    stop_token_ids: frozenset[int] = frozenset()
    state: RequestState = RequestState.WAITING
    seq: SequenceKV | None = None
    prefill_cursor: int = 0  # 已写入 KV 的输入 token 数（分块 prefill 用）
    out_ids: list[int] = field(default_factory=list)
    next_token: int | None = None
    events: queue.Queue = field(default_factory=queue.Queue)
    metrics: RequestMetrics = field(default_factory=lambda: RequestMetrics(time.perf_counter()))

    # ---- 事件通道（scheduler -> HTTP 线程）----
    def emit_token(self, token_id: int, now: float) -> None:
        self.out_ids.append(token_id)
        self.metrics.token_times.append(now)
        self.metrics.output_tokens = len(self.out_ids)
        self.events.put({"type": "token", "id": token_id})

    def emit_done(self, reason: str) -> None:
        self.events.put({
            "type": "done",
            "finish_reason": reason,
            "metrics": self.metrics.summary(),
            "out_tokens": self.metrics.output_tokens,
        })

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_ids)
