"""调度器单测：用 FakeCore 在 CPU 上验证状态机、准入、取消与页账，不加载模型。

FakeCore 的 token 由 seq.num_tokens 派生（递增），EOS 场景用 emit 回调注入。
"""

from __future__ import annotations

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
        seq.append_slots(len(ids))
        self.prefill_calls += 1
        return self._logits(self.emit(seq))

    def decode(self, seqs: list[SequenceKV], tokens: list[int]) -> list[FakeLogits]:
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
        if st.total == 0 and not sched.waiting and not sched.running:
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
