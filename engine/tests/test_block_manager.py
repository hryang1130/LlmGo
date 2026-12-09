"""BlockManager / SequenceKV / KVCache 单元测试。

覆盖 doc 03 要求：分配/释放/引用计数/重复释放防护、跨页 slot
（页边界 3/4/5，对应 256 页规格的 255/256/257 同构场景）、
写后 gather 一致性、未写区域不被污染、补齐行（slot=-1）跳过。
"""

import pytest
import torch

from engine.cache import BlockManager, KVCache, KVPoolExhausted, SequenceKV


def test_alloc_free_recycle():
    bm = BlockManager(num_pages=4, page_size=8)
    pages = [bm.allocate() for _ in range(4)]
    assert sorted(pages) == [0, 1, 2, 3]
    assert bm.num_free_pages == 0
    with pytest.raises(KVPoolExhausted):
        bm.allocate()
    bm.free(pages[1])
    assert bm.num_free_pages == 1
    assert bm.allocate() == pages[1]  # 释放后可复用


def test_refcount_and_double_free():
    bm = BlockManager(num_pages=2, page_size=8)
    p = bm.allocate()
    bm.incref(p)
    bm.free(p)
    assert bm.num_free_pages == 1  # 仍有 1 个引用，页不回收（另有 1 页从未分配）
    bm.free(p)
    assert bm.num_free_pages == 2
    with pytest.raises(AssertionError):
        bm.free(p)  # 重复释放


def test_cross_page_slots():
    bm = BlockManager(num_pages=4, page_size=4)
    seq = SequenceKV(bm)
    slots = seq.append_slots(3)  # 页内：0,1,2
    assert slots.tolist() == [0, 1, 2]
    assert len(seq.block_table) == 1
    slots = seq.append_slots(3)  # 跨页边界 3|4,5
    assert slots.tolist() == [3, 4, 5]
    assert len(seq.block_table) == 2  # 第 2 页按需分配
    assert seq.num_tokens == 6
    seq.release()
    assert bm.num_free_pages == 4


def test_kv_write_gather_and_untouched():
    torch.manual_seed(0)
    L, P, S, H, D = 2, 4, 4, 2, 3
    cache = KVCache(L, P, S, H, D)
    bm = BlockManager(P, S)
    seq = SequenceKV(bm)

    n = 6
    slots = seq.append_slots(n)
    k = torch.randn(n, H, D)
    v = torch.randn(n, H, D)
    cache.write(0, slots, k, v)

    k_out, v_out = cache.gather(0, seq.block_table, n)
    assert torch.equal(k_out, k)
    assert torch.equal(v_out, v)
    # 未写区域保持 0：第 2 页的 offset 2..3，以及其他页
    assert cache.k[0, seq.block_table[1], 2:].abs().sum() == 0
    untouched_pages = [p for p in range(P) if p not in seq.block_table]
    assert cache.k[0, untouched_pages].abs().sum() == 0
    assert cache.v[0, untouched_pages].abs().sum() == 0


def test_kv_write_skip_negative_slot():
    cache = KVCache(1, 2, 4, 2, 3)
    slots = torch.tensor([0, -1, 1])
    k = torch.randn(3, 2, 3)
    v = torch.randn(3, 2, 3)
    cache.write(0, slots, k, v)
    assert torch.equal(cache.k[0, 0, 0], k[0])
    assert torch.equal(cache.k[0, 0, 1], k[2])
    assert cache.k[0, 0, 2:].abs().sum() == 0  # -1 行未写
