"""调度器单测：用 FakeCore 在 CPU 上验证状态机、准入、取消与页账，不加载模型。

FakeCore 的 token 由 seq.num_tokens 派生（递增），EOS 场景用 emit 回调注入。
"""

from __future__ import annotations

import pytest

from engine.batch import RequestState
from engine.cache import BlockManager, SequenceKV
from engine.scheduler import Scheduler


class FakeLogits:
    """最小 logits 桩：贪心路径只需要 argmax。让调度器单测不依赖 torch。"""

    def __init__(self, tok: int) -> None:
        self.tok = tok

    def argmax(self, dim: int = -1) -> int:
        return self.tok


class FakeCore:
    def __init__(self, num_pages: int = 16, page_size: int = 4, vocab: int = 32, emit=None):
        self.blocks = BlockManager(num_pages, page_size)
        self.vocab = vocab
        self.emit = emit or (lambda seq: seq.num_tokens)
        self.prefill_calls = 0
        self.prefill_chunks: list[int] = []
        self.events: list[str] = []
        self.decode_batches: list[int] = []
        self.decode_calls = 0

    def new_seq(self) -> SequenceKV:
        return SequenceKV(self.blocks)

    @property
    def num_free_pages(self) -> int:
        return self.blocks.num_free_pages

    @property
    def num_total_pages(self) -> int:
        return self.blocks.num_pages

    def pages_needed(self, num_tokens: int) -> int:
        return self.blocks.pages_for(num_tokens)

    def _logits(self, tok: int) -> FakeLogits:
        return FakeLogits(tok % self.vocab)

    def prefill(self, seq: SequenceKV, ids: list[int]) -> FakeLogits:
        self.events.append("prefill")
        seq.append_slots(len(ids))
        self.prefill_calls += 1
        return self._logits(self.emit(seq))

    def prefill_chunk(self, seq: SequenceKV, ids: list[int], *, is_last: bool = True):
        self.events.append("prefill_chunk")
        seq.append_slots(len(ids))
        self.prefill_calls += 1
        self.prefill_chunks.append(len(ids))
        if not is_last:
            return None
        return self._logits(self.emit(seq))

    def decode(self, seqs: list[SequenceKV], tokens: list[int]) -> list[FakeLogits]:
        self.events.append("decode")
        self.decode_calls += 1
        self.decode_batches.append(len(seqs))
        outs = []
        for s in seqs:
            s.append_slots(1)
            outs.append(self._logits(self.emit(s)))
        return outs


def _run_until_idle(sched: Scheduler, max_steps: int = 200) -> int:
    steps = 0
    while steps < max_steps:
        st = sched.step()
        steps += 1
        if (st.total == 0 and not sched.waiting and not sched.running
                and not sched.prefilling):
            return steps
    raise AssertionError("调度器未在预期步数内空闲")


def test_single_request_greedy_finishes_and_releases():
    core = FakeCore(num_pages=8, page_size=4)
    sched = Scheduler(core, max_batch_size=4)
    req = sched.submit("a", prompt_ids=[1, 2, 3, 4], max_tokens=3)
    _run_until_idle(sched)

    assert req.state is RequestState.FINISHED
    assert req.metrics.finish_reason == "length"
    assert len(req.out_ids) == 3
    # token 由 num_tokens 派生：prefill 后 num_tokens=4 -> 4；之后每步 +1
    assert req.out_ids == [4, 5, 6]
    assert core.num_free_pages == core.num_total_pages  # 页全部回收


def test_eos_stops_early():
    core = FakeCore(num_pages=8, page_size=8, emit=lambda seq: 2 if seq.num_tokens >= 3 else 9)
    sched = Scheduler(core, max_batch_size=2, stop_token_ids={2})
    req = sched.submit("b", prompt_ids=[1], max_tokens=10)
    _run_until_idle(sched)

    assert req.state is RequestState.FINISHED
    assert req.metrics.finish_reason == "stop"
    assert req.out_ids[-1] == 2
    assert len(req.out_ids) == 3


def test_cancel_waiting_request_uses_no_pages():
    core = FakeCore(num_pages=1, page_size=4)
    sched = Scheduler(core, max_batch_size=1, reserve_pages=0)
    first = sched.submit("r1", prompt_ids=[1, 2, 3, 4], max_tokens=5)
    second = sched.submit("r2", prompt_ids=[1, 2, 3, 4], max_tokens=5)

    sched.step()  # 只准入 r1，页占满
    assert first.state is RequestState.RUNNING
    assert second.state is RequestState.WAITING

    assert sched.cancel("r2") is True
    assert second.state is RequestState.ABORTED
    ev = second.events.get_nowait()
    assert ev["type"] == "done" and ev["finish_reason"] == "cancelled"
    assert core.num_free_pages == 0  # r1 仍占着


def test_cancel_running_releases_pages_next_step():
    core = FakeCore(num_pages=8, page_size=4)
    sched = Scheduler(core, max_batch_size=4)
    req = sched.submit("c", prompt_ids=[1, 2, 3, 4], max_tokens=10)
    sched.step()  # prefill
    assert req.state is RequestState.RUNNING
    used = core.num_total_pages - core.num_free_pages
    assert used == 1

    sched.cancel("c")
    sched.step()  # 回收
    assert req.state is RequestState.ABORTED
    assert req.metrics.finish_reason == "cancelled"
    assert core.num_free_pages == core.num_total_pages


def test_admission_waits_for_free_pages():
    core = FakeCore(num_pages=2, page_size=4)
    sched = Scheduler(core, max_batch_size=4, reserve_pages=0)
    reqs = [sched.submit(f"q{i}", prompt_ids=[1, 2, 3, 4], max_tokens=1) for i in range(3)]

    sched.step()
    assert reqs[0].state is RequestState.FINISHED  # max_tokens=1，prefill 后即完成
    sched.step()
    assert reqs[1].state is RequestState.FINISHED
    sched.step()
    assert reqs[2].state is RequestState.FINISHED  # 页被前两条释放后复用
    assert core.num_free_pages == core.num_total_pages


def test_batch_decode_groups_concurrent_requests():
    core = FakeCore(num_pages=16, page_size=4)
    sched = Scheduler(core, max_batch_size=4, reserve_pages=0)
    reqs = [sched.submit(f"m{i}", prompt_ids=[1, 2, 3, 4], max_tokens=4) for i in range(4)]
    _run_until_idle(sched)

    assert all(r.state is RequestState.FINISHED for r in reqs)
    assert max(core.decode_batches) == 4, f"未形成 4 路批量 decode: {core.decode_batches}"
    assert core.num_free_pages == core.num_total_pages


def test_no_page_leak_with_mixed_finish_and_cancel():
    core = FakeCore(num_pages=16, page_size=4, emit=lambda seq: 2 if seq.num_tokens >= 6 else 7)
    sched = Scheduler(core, max_batch_size=4, stop_token_ids={2}, reserve_pages=0)
    reqs = [sched.submit(f"x{i}", prompt_ids=[1, 2, 3, 4], max_tokens=8) for i in range(4)]
    for _ in range(6):
        sched.step()
    sched.cancel("x3")
    _run_until_idle(sched)

    assert core.num_free_pages == core.num_total_pages
    assert sched.num_finished + sched.num_aborted == 4
    assert sched.summary()["kv"]["free_pages"] == core.num_total_pages


# ---------------- M3：固定/自适应 token 预算 + chunked prefill ----------------

def test_fixed_chunked_prefill_cursor_and_finish():
    core = FakeCore(num_pages=200, page_size=4, vocab=1000)
    sched = Scheduler(core, max_batch_size=4, max_model_len=4096,
                      schedule="fixed", step_cap=1024, chunk_cap=128,
                      prefill_budget=128)
    req = sched.submit("long", prompt_ids=list(range(1, 301)), max_tokens=3)

    st = sched.step()
    assert req.state is RequestState.PREFILLING
    assert req.prefill_cursor == 128
    assert (st.prefill, st.prefill_tokens, st.decode) == (1, 128, 0)
    assert req.out_ids == []
    assert sched.reserved == {"long": 75 - 32}

    st = sched.step()
    assert req.state is RequestState.PREFILLING
    assert req.prefill_cursor == 256
    assert core.prefill_chunks == [128, 128]
    assert st.prefill_tokens == 128

    st = sched.step()  # 末块 44：prefill 完成，发出首个 token
    assert req.state is RequestState.RUNNING
    assert req.prefill_cursor == 300
    assert core.prefill_chunks == [128, 128, 44]
    assert len(req.out_ids) == 1
    assert sched.reserved == {}

    sched.step()
    sched.step()
    assert req.state is RequestState.FINISHED
    assert len(req.out_ids) == 3
    assert core.num_free_pages == core.num_total_pages


def test_fixed_mixes_decode_and_prefill_in_same_step():
    core = FakeCore(num_pages=200, page_size=4, vocab=1000)
    sched = Scheduler(core, max_batch_size=4, schedule="fixed",
                      step_cap=1024, chunk_cap=256, prefill_budget=128)
    a = sched.submit("a", prompt_ids=[1, 2, 3, 4], max_tokens=5)
    sched.step()
    assert a.state is RequestState.RUNNING

    b = sched.submit("b", prompt_ids=list(range(1, 201)), max_tokens=5)
    st = sched.step()
    assert st.decode == 1 and st.prefill == 1 and st.prefill_tokens == 128
    assert b.state is RequestState.PREFILLING
    assert b.prefill_cursor == 128
    assert core.prefill_chunks == [4, 128]
    assert core.events[-2:] == ["decode", "prefill_chunk"]

    st = sched.step()
    assert st.decode == 1 and st.prefill == 1 and st.prefill_tokens == 72
    assert b.state is RequestState.RUNNING
    assert b.prefill_cursor == 200
    assert len(b.out_ids) == 1


def test_fixed_prefill_budget_limits_chunk_with_active_decode():
    core = FakeCore(num_pages=200, page_size=4, vocab=1000)
    sched = Scheduler(core, max_batch_size=4, schedule="fixed",
                      step_cap=1024, chunk_cap=512, prefill_budget=128)
    c = sched.submit("c", prompt_ids=[1, 2, 3, 4], max_tokens=10)
    sched.step()
    assert c.state is RequestState.RUNNING

    a = sched.submit("a", prompt_ids=list(range(1, 401)), max_tokens=2)
    st = sched.step()
    # Decode 占 1 token → P_budget=min(128, 1024-1)=128；chunk_cap=512 不放大预算
    assert st.decode == 1 and st.prefill_tokens == 128
    assert a.state is RequestState.PREFILLING
    assert a.prefill_cursor == 128


def test_fixed_admission_accounts_for_reserved_pages():
    core = FakeCore(num_pages=3, page_size=4, vocab=1000)
    sched = Scheduler(core, max_batch_size=2, schedule="fixed",
                      step_cap=1024, chunk_cap=4, prefill_budget=128)
    a = sched.submit("a", prompt_ids=list(range(1, 13)), max_tokens=1)
    sched.step()
    assert a.state is RequestState.PREFILLING
    assert sched.reserved == {"a": 2}
    assert core.num_free_pages == 2

    b = sched.submit("b", prompt_ids=[1, 2, 3, 4], max_tokens=1)
    sched.step()
    # 空闲页 1 已全部被 a 的未分配预留占用，b 不能准入
    assert b.state is RequestState.WAITING
    assert sched.reserved == {"a": 1}

    sched.step()  # a 最后一块完成并释放页，b 同轮准入并完成
    assert a.state is RequestState.FINISHED
    assert b.state is RequestState.FINISHED
    assert sched.reserved == {}
    assert core.prefill_chunks == [4, 4, 4, 4]
    assert core.num_free_pages == core.num_total_pages


def test_fixed_cancel_prefilling_releases_reservation_and_pages():
    core = FakeCore(num_pages=8, page_size=4)
    sched = Scheduler(core, max_batch_size=2, schedule="fixed",
                      step_cap=1024, chunk_cap=4, prefill_budget=128)
    req = sched.submit("x", prompt_ids=list(range(1, 13)), max_tokens=5)
    sched.step()
    assert req.state is RequestState.PREFILLING
    assert sched.reserved == {"x": 2}
    assert core.num_free_pages == 7

    assert sched.cancel("x") is True
    st = sched.step()
    assert req.state is RequestState.ABORTED
    assert req.metrics.finish_reason == "cancelled"
    assert sched.reserved == {}
    assert core.num_free_pages == core.num_total_pages
    ev = req.events.get_nowait()
    assert ev["type"] == "done" and ev["finish_reason"] == "cancelled"
    assert st.finished == 1


def test_fixed_rejects_too_long_waiting_request():
    sched = Scheduler(FakeCore(num_pages=8, page_size=4), max_batch_size=2,
                      max_model_len=10, schedule="fixed")
    req = sched.submit("t", prompt_ids=[1] * 10, max_tokens=1)
    sched.step()
    assert req.state is RequestState.ABORTED
    assert req.metrics.finish_reason == "too_long"
    assert not sched.waiting


def test_fixed_starvation_serves_oldest_waiting_first():
    now = [100.0]
    core = FakeCore(num_pages=200, page_size=4, vocab=1000)
    sched = Scheduler(core, max_batch_size=4, schedule="fixed",
                      step_cap=1024, chunk_cap=128, prefill_budget=128,
                      starvation_ms=1000.0, starvation_tokens=64,
                      clock=lambda: now[0])
    c = sched.submit("c", prompt_ids=[1, 2, 3, 4], max_tokens=20)
    sched.step()
    assert c.state is RequestState.RUNNING

    a = sched.submit("a", prompt_ids=list(range(1, 301)), max_tokens=10)
    now[0] = 100.1
    sched.step()
    assert a.state is RequestState.PREFILLING and a.prefill_cursor == 128

    b = sched.submit("b", prompt_ids=list(range(1, 81)), max_tokens=10)
    now[0] = 102.5  # b 已等待 2.3s，超过 starvation_ms=1s
    st = sched.step()
    assert b.state is RequestState.PREFILLING
    assert b.prefill_cursor == 64  # 先拿 starvation_tokens=64
    assert a.prefill_cursor == 192  # 剩余 64 token 预算给进行中的 a
    assert st.decode == 1 and st.prefill == 2 and st.prefill_tokens == 128
    assert core.prefill_chunks == [4, 128, 64, 64]


def test_adaptive_budget_controller_rules():
    now = [100.0]
    sched = Scheduler(FakeCore(num_pages=8, page_size=4), max_batch_size=4,
                      schedule="adaptive", step_cap=2048, chunk_cap=512,
                      prefill_budget=512, itl_target=0.05, itl_window=0.5,
                      itl_min_samples=4, clock=lambda: now[0])

    sched._window_itl[:] = [0.1, 0.1, 0.1, 0.1]
    now[0] = 100.6
    sched._update_adaptive_budget(now[0])
    assert sched.prefill_budget == 256
    assert sched.budget_updates == 1

    # 样本不足不累积恢复窗口
    sched._window_itl[:] = [0.01] * 3
    now[0] += 0.6
    sched._update_adaptive_budget(now[0])
    assert sched.prefill_budget == 256

    # 连续 3 个低延迟窗口才 +128，之后每 3 个低延迟窗口再加一档
    for expected in (256, 256, 384, 384, 384, 512, 512, 512, 640):
        sched._window_itl[:] = [0.01] * 4
        now[0] += 0.6
        sched._update_adaptive_budget(now[0])
        assert sched.prefill_budget == expected

    # 中间值（0.8*target <= p95 <= target）保持并重置连续恢复计数
    sched._window_itl[:] = [0.045] * 4
    now[0] += 0.6
    sched._update_adaptive_budget(now[0])
    assert sched.prefill_budget == 640
    for _ in range(2):
        sched._window_itl[:] = [0.01] * 4
        now[0] += 0.6
        sched._update_adaptive_budget(now[0])
    assert sched.prefill_budget == 640

    # 下限裁剪
    sched.prefill_budget = 128
    sched._window_itl[:] = [0.1] * 4
    now[0] += 0.6
    sched._update_adaptive_budget(now[0])
    assert sched.prefill_budget == 128


def test_fixed_budget_config_validation():
    core = FakeCore()
    with pytest.raises(ValueError):
        Scheduler(core, max_batch_size=8, schedule="fixed", step_cap=100)
    with pytest.raises(ValueError):
        Scheduler(core, schedule="unknown")
    with pytest.raises(ValueError):
        Scheduler(core, schedule="fixed", prefill_budget=64)
    with pytest.raises(ValueError):
        Scheduler(core, schedule="fixed", chunk_cap=0)


def test_naive_decode_stats_reports_tokens():
    core = FakeCore(num_pages=8, page_size=4)
    sched = Scheduler(core, max_batch_size=2)
    sched.submit("a", prompt_ids=[1, 2, 3, 4], max_tokens=2)
    sched.step()  # prefill
    st = sched.step()  # decode 1 token
    assert st.decode == 1 and st.decode_tokens == 1


# ---------------- M3 抢占重算 / 事件幂等 / 队列策略 / 自适应窗口 ----------------

def test_preemption_recomputes_without_duplicate_tokens():
    core = FakeCore(num_pages=3, page_size=4, vocab=32)
    sched = Scheduler(core, max_batch_size=2, schedule="fixed",
                      step_cap=1024, chunk_cap=4, prefill_budget=128,
                      max_preemptions=3)
    a = sched.submit("a", prompt_ids=[1, 2, 3, 4], max_tokens=3)
    b = sched.submit("b", prompt_ids=[1, 2, 3, 4], max_tokens=3)
    steps = 0
    while sched.waiting or sched.running or sched.prefilling or sched.recomputing:
        sched.step()
        steps += 1
        if steps > 40:
            raise AssertionError("抢占重算未收敛")
    assert a.state is RequestState.FINISHED and b.state is RequestState.FINISHED
    # FakeCore token 由 seq.num_tokens 派生：prefill 4 -> 4, decode 5, 6
    assert a.out_ids == [4, 5, 6]
    assert b.out_ids == [4, 5, 6]
    assert a.metrics.preemptions >= 1
    assert a.metrics.recompute_tokens >= len(a.prompt_ids)
    assert sched.num_preemptions >= 1
    assert a.attempt_id == a.metrics.preemptions
    assert core.num_free_pages == core.num_total_pages
    assert sched.reserved == {}
    summary = sched.summary()
    assert summary["requests"]["preemptions"] == sched.num_preemptions
    assert summary["kv"]["free_pages"] == core.num_total_pages


def test_preemption_limit_aborts_with_reason():
    core = FakeCore(num_pages=3, page_size=4, vocab=32)
    sched = Scheduler(core, max_batch_size=2, schedule="fixed",
                      step_cap=1024, chunk_cap=4, prefill_budget=128,
                      max_preemptions=0)
    a = sched.submit("a", prompt_ids=[1, 2, 3, 4], max_tokens=4)
    b = sched.submit("b", prompt_ids=[1, 2, 3, 4], max_tokens=4)
    for _ in range(30):
        sched.step()
        if not (sched.waiting or sched.running or sched.prefilling or sched.recomputing):
            break
    aborted = [r for r in (a, b) if r.state is RequestState.ABORTED]
    assert aborted and aborted[0].metrics.finish_reason == "preempt_limit"
    assert core.num_free_pages == core.num_total_pages
    assert sched.reserved == {}


def test_event_done_is_settled_once_and_rejects_stale_attempt():
    from engine.batch import Request

    req = Request(req_id="r", prompt_ids=[1, 2], max_tokens=2)
    assert req.emit_done("length") is True
    assert req.emit_done("length") is False
    assert req.emit_done("stop", attempt_id=req.attempt_id + 1) is False
    ev = req.events.get_nowait()
    assert ev["type"] == "done" and ev["attempt_id"] == 0 and ev["finish_reason"] == "length"
    assert req.events.empty()


@pytest.mark.parametrize("policy,first", [("fifo", "long"), ("shortest", "short")])
def test_queue_policy_fifo_vs_shortest_remaining(policy, first):
    core = FakeCore(num_pages=16, page_size=4)
    sched = Scheduler(core, max_batch_size=1, schedule="fixed",
                      step_cap=1024, chunk_cap=128, prefill_budget=128,
                      queue_policy=policy)
    long_req = sched.submit("long", prompt_ids=[1] * 12, max_tokens=5)
    short_req = sched.submit("short", prompt_ids=[2] * 4, max_tokens=5)
    sched.step()
    admitted = long_req if first == "long" else short_req
    waiting = short_req if first == "long" else long_req
    assert admitted.state is RequestState.RUNNING
    assert waiting.state is RequestState.WAITING


def test_adaptive_budget_carries_insufficient_samples():
    now = [100.0]
    sched = Scheduler(FakeCore(num_pages=8, page_size=4), max_batch_size=4,
                      schedule="adaptive", step_cap=2048, chunk_cap=512,
                      prefill_budget=512, itl_target=0.05, itl_window=0.5,
                      itl_min_samples=4, clock=lambda: now[0])
    sched._window_itl[:] = [0.1, 0.1]
    now[0] = 100.6
    sched._update_adaptive_budget(now[0])
    assert sched.prefill_budget == 512
    assert len(sched._window_itl) == 2  # 样本不足时保留，等凑够
    sched._window_itl.extend([0.1, 0.1])
    now[0] += 0.6
    sched._update_adaptive_budget(now[0])
    assert sched.prefill_budget == 256
    assert sched._window_itl == []
