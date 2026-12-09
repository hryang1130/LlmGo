"""分页 attention 正确性：gather 路径 vs 直接 SDPA 参考。

模拟 prefill + decode 写入后，从 KV 池 gather 出的 K/V 做 attention，
必须与同一批 K/V 直接 SDPA 的结果按位一致。覆盖跨页、交换物理页、
GQA 扩展。
"""

import torch

from engine.cache import BlockManager, KVCache, SequenceKV
from engine.layers import sdpa_attention


def _reference(q, k, v):
    return sdpa_attention(q, k, v, causal=False)


def test_paged_gather_matches_direct():
    torch.manual_seed(1)
    S, Hq, Hkv, D = 4, 4, 2, 8
    cache = KVCache(1, num_pages=4, page_size=S, num_kv_heads=Hkv, head_dim=D)
    bm = BlockManager(4, S)
    seq = SequenceKV(bm)

    n = 7  # 跨页
    slots = seq.append_slots(n)
    k = torch.randn(n, Hkv, D)
    v = torch.randn(n, Hkv, D)
    cache.write(0, slots, k, v)

    q = torch.randn(1, 1, Hq, D)
    k_out, v_out = cache.gather(0, seq.block_table, n)
    paged = sdpa_attention(q, k_out.unsqueeze(0), v_out.unsqueeze(0), causal=False)
    direct = _reference(q, k.unsqueeze(0), v.unsqueeze(0))
    assert torch.equal(paged, direct)


def test_swapped_physical_pages():
    """相同逻辑位置落在不同物理页：逻辑顺序由 block table 决定。"""
    torch.manual_seed(2)
    S, H, D = 4, 2, 8
    cache = KVCache(1, 4, S, H, D)

    # 序列 A：页 [0, 1]；序列 B：同内容放页 [3, 2]（顺序颠倒）
    bm_a, bm_b = BlockManager(4, S), BlockManager(4, S)
    seq_a, seq_b = SequenceKV(bm_a), SequenceKV(bm_b)
    seq_a.block_table = [0, 1]
    seq_b.block_table = [3, 2]
    n = 6
    k = torch.randn(n, H, D)
    v = torch.randn(n, H, D)
    slots_a = torch.tensor([0, 1, 2, 3, 4, 5])  # 页0|页1
    slots_b = torch.tensor([(3 if t < S else 2) * S + t % S for t in range(n)])
    cache.write(0, slots_a, k, v)
    cache.write(0, slots_b, k, v)

    ka, va = cache.gather(0, seq_a.block_table, n)
    kb, vb = cache.gather(0, seq_b.block_table, n)
    assert torch.equal(ka, kb)
    assert torch.equal(va, vb)


def test_slot_allocated_once_per_forward():
    """回归：物理槽必须每次 forward 只分配一次（曾误在每层 attention 内分配，
    28 层把 num_tokens 加了 28 倍，decode 时从缓存 gather 出错乱序列）。"""
    from engine.models.qwen3 import Qwen3ForCausalLM

    cfg = dict(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        vocab_size=50, max_position_embeddings=64, rope_theta=10000.0,
        rms_norm_eps=1e-6, tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg)
    cache = KVCache(2, 8, 4, 2, 8)
    seq = SequenceKV(BlockManager(8, 4))

    ids = torch.randint(0, 50, (1, 5))
    logits = model(ids, cache, [seq], "prefill")
    assert logits.shape == (1, 5, 50)  # 全位置 logits
    assert seq.num_tokens == 5
    model(torch.tensor([[1]]), cache, [seq], "decode")
    assert seq.num_tokens == 6  # 不是 5 + 2层 + 2层


def test_gqa_expansion():
    torch.manual_seed(3)
    q = torch.randn(1, 5, 8, 16)
    k = torch.randn(1, 5, 2, 16)
    v = torch.randn(1, 5, 2, 16)
    out = sdpa_attention(q, k, v, causal=True)
    assert out.shape == (1, 5, 8, 16)
    assert not torch.isnan(out).any()
