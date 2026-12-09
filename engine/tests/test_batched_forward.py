"""批量 decode 与逐条 decode 的数值等价性（纯 CPU、随机小模型，不需要权重下载）。

这是 M1 最关键的单测：KVBatch 的页表 padding + seq_lens mask 一旦算错，
不同序列的 KV 会串味，argmax 立刻分叉。小模型（2 层、head_dim 16、页大小 4）
故意让一条序列跨 10 个物理页，把跨页 gather 也覆盖到。
"""

from __future__ import annotations

import torch

from engine.cache import BlockManager, KVCache, SequenceKV
from engine.models.qwen3 import Qwen3ForCausalLM

CFG = {
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "vocab_size": 100,
    "max_position_embeddings": 512,
    "rope_theta": 10_000.0,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
}


def _build(num_pages: int = 64, page_size: int = 4):
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(CFG, device="cpu", dtype=torch.float32)
    kv = KVCache(
        CFG["num_hidden_layers"], num_pages, page_size,
        CFG["num_key_value_heads"], CFG["head_dim"], device="cpu", dtype=torch.float32,
    )
    blocks = BlockManager(num_pages, page_size)
    return model, kv, blocks


def _single(model, kv, blocks, ids: list[int], steps: int) -> list[torch.Tensor]:
    seq = SequenceKV(blocks)
    lg = model(torch.tensor([ids]), kv, [seq], "prefill")[0, -1]
    out = [lg.clone()]
    for _ in range(steps):
        lg = model(torch.tensor([[int(lg.argmax())]]), kv, [seq], "decode")[0, -1]
        out.append(lg.clone())
    seq.release()
    return out


def _batched(model, kv, blocks, ids_list: list[list[int]], steps: int) -> list[list[torch.Tensor]]:
    seqs = [SequenceKV(blocks) for _ in ids_list]
    lgs = [model(torch.tensor([ids]), kv, [s], "prefill")[0, -1]
           for ids, s in zip(ids_list, seqs)]
    out = [[lg.clone() for lg in lgs]]
    for _ in range(steps):
        toks = [int(lg.argmax()) for lg in lgs]
        lgs = model(torch.tensor([[t] for t in toks]), kv, seqs, "decode")
        out.append([lg.clone() for lg in lgs])
    for s in seqs:
        s.release()
    return out


def test_batched_decode_matches_sequential():
    model, kv, blocks = _build()
    ids_list = [[3, 5, 7], [11, 13, 17, 19, 23], list(range(30, 60))]
    steps = 6

    ref = [_single(model, kv, blocks, ids, steps) for ids in ids_list]
    bat = _batched(model, kv, blocks, ids_list, steps)

    assert blocks.num_free_pages == blocks.num_pages  # 页全部回收
    worst = 0.0
    for i, ids in enumerate(ids_list):
        for step in range(steps + 1):
            a, b = ref[i][step], bat[step][i]
            worst = max(worst, float((a - b).abs().max()))
            assert int(a.argmax()) == int(b.argmax()), (
                f"seq{i} step{step} argmax 分叉: ref={int(a.argmax())} batch={int(b.argmax())}"
            )
    assert worst < 1e-5, f"批量 decode 与逐条 decode 数值差 {worst:.3e}"


def test_single_seq_batch_of_one():
    """B=1 的批量路径（gather + mask）必须与单序列 decode 完全一致。"""
    model, kv, blocks = _build()
    ids = list(range(5, 21))
    ref = _single(model, kv, blocks, ids, 4)
    bat = _batched(model, kv, blocks, [ids], 4)[1:]
    for step in range(len(bat)):
        assert (ref[step + 1] - bat[step][0]).abs().max() < 1e-5


def test_page_growth_across_boundary():
    """单条序列长度跨过页边界后仍与逐条路径一致（页增长时新页从池里取）。"""
    model, kv, blocks = _build(page_size=4, num_pages=32)
    ids = list(range(1, 10))  # 9 token -> 3 页，decode 到第 12 个 token 再跨一页
    ref = _single(model, kv, blocks, ids, 8)
    bat = _batched(model, kv, blocks, [ids], 8)
    for step in range(9):
        assert (ref[step] - bat[step][0]).abs().max() < 1e-5
    assert blocks.num_free_pages == blocks.num_pages
