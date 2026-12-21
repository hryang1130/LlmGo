"""M4 多轮前缀缓存：完整页哈希链、隔离域、页准入与 LRU/FIFO/成本淘汰。"""
from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file

from engine.cache import BlockManager, KVCache
from engine.config import EngineConfig
from engine.core import ModelCore
from engine.models.qwen3 import Qwen3ForCausalLM
from engine.prefix_cache import PrefixCache
from engine.scheduler import Scheduler

CFG = dict(
    hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    vocab_size=64, max_position_embeddings=1024, rms_norm_eps=1e-6,
    tie_word_embeddings=False,
)


def _model_dir(tmp_path):
    import json

    torch.manual_seed(17)
    (tmp_path / "config.json").write_text(json.dumps(CFG), encoding="utf8")
    save_file(Qwen3ForCausalLM(CFG).state_dict(), str(tmp_path / "model.safetensors"))
    return tmp_path


def _core(tmp_path, policy="lru", num_pages=32, page_size=4):
    return ModelCore(EngineConfig(
        str(_model_dir(tmp_path)), page_size=page_size, num_pages=num_pages,
        prefix_cache=policy,
    ))


def _ids(n: int, start: int = 1) -> list[int]:
    return [((start + i) % 63) + 1 for i in range(n)]


# ---------------- ModelCore 端到端 ----------------

def test_cold_warm_prefix_matches_full_and_releases(tmp_path):
    ref = ModelCore(EngineConfig(str(_model_dir(tmp_path)), page_size=4, num_pages=32))
    core = _core(tmp_path, "lru")
    ids = _ids(14)

    s_ref = ref.new_seq()
    full = ref.prefill(s_ref, ids)
    s_ref.release()
    assert ref.num_free_pages == ref.num_total_pages

    s1 = core.new_seq()
    cold = core.prefill(s1, ids)
    torch.testing.assert_close(cold, full, rtol=1e-4, atol=1e-5)
    assert core.prefix_cache.resident_pages == 3  # 14 tokens -> 3 个完整页
    s1.release()
    assert core.num_free_pages == 29 and core.num_evictable_pages == 3

    s2 = core.new_seq()
    matched = core.attach_prefix(s2, ids)
    assert matched == 12  # floor((14 - 1) / 4) * 4
    assert len(s2.block_table) == 3 and s2.num_tokens == 12
    warm = core.prefill(s2, ids[12:])
    torch.testing.assert_close(warm, full, rtol=1e-4, atol=1e-5)
    assert core.prefix_cache.stats["hit_pages"] == 3
    assert core.prefix_cache.stats["reused_tokens"] == 12
    s2.release()
    assert core.num_free_pages == 29 and core.num_evictable_pages == 3

    core.clear_prefix_cache()
    assert core.num_free_pages == core.num_total_pages == 32


def test_max_reusable_pages_leaves_one_input_token(tmp_path):
    core = _core(tmp_path, "lru")
    for length, expected in [(8, 4), (9, 8)]:
        ids = _ids(length)
        s = core.new_seq()
        core.prefill(s, ids)
        s.release()
        probe = core.new_seq()
        assert core.attach_prefix(probe, ids) == expected
        probe.release()
        core.clear_prefix_cache()


def test_domain_isolation_zero_hits(tmp_path):
    core = _core(tmp_path, "lru")
    ids = _ids(12)
    s = core.new_seq()
    core.prefill(s, ids, domain="tenant-a")
    s.release()

    other = core.new_seq()
    assert core.attach_prefix(other, ids, domain="tenant-b") == 0
    other.release()

    same = core.new_seq()
    assert core.attach_prefix(same, ids, domain="tenant-a") == 8
    same.release()
    core.clear_prefix_cache()
    assert core.num_free_pages == core.num_total_pages


def test_prefix_mid_modification_falls_back_to_common_prefix(tmp_path):
    core = _core(tmp_path, "lru")
    base = _ids(14)
    s = core.new_seq()
    core.prefill(s, base)
    s.release()

    changed = list(base)
    changed[9] = 63 if changed[9] != 63 else 62  # 第 3 页内被修改
    probe = core.new_seq()
    # 前 8 个 token（2 个完整页）可复用；第 3 页 token 不同，必须重算
    assert core.attach_prefix(probe, changed) == 8
    probe.release()
    core.clear_prefix_cache()


def test_shared_prefix_cancel_does_not_affect_other(tmp_path):
    core = _core(tmp_path, "lru", num_pages=32)
    ids = _ids(12)
    s = core.new_seq()
    core.prefill(s, ids)
    s.release()

    a = core.new_seq()
    b = core.new_seq()
    assert core.attach_prefix(a, ids) == 8
    assert core.attach_prefix(b, ids) == 8
    assert core.num_evictable_pages == 1 and core.num_free_pages == 29
    a.release()  # 取消/释放 a，不得改变 b 或缓存条目
    assert core.num_evictable_pages == 1 and core.num_free_pages == 29
    ref = core.new_seq()
    ref_logits = core.prefill(ref, ids)
    ref.release()
    b_logits = core.prefill(b, ids[8:])
    torch.testing.assert_close(b_logits, ref_logits, rtol=1e-4, atol=1e-5)
    b.release()
    core.clear_prefix_cache()
    assert core.num_free_pages == core.num_total_pages == 32


def test_decode_publishes_completed_pages(tmp_path):
    core = _core(tmp_path, "lru")
    ids = _ids(6)  # 只有 1 个完整页，剩 2 个 token 由 decode 补齐第 2 页
    s = core.new_seq()
    core.prefill(s, ids)
    assert core.prefix_cache.resident_pages == 1
    toks = [7, 8]
    for tok in toks:
        core.decode([s], [tok])
    assert core.prefix_cache.resident_pages == 2
    seq_tokens = list(ids[:6]) + toks
    probe = core.new_seq()
    assert core.attach_prefix(probe, seq_tokens) == 4  # (len-1)//4 = 1 page
    probe.release()
    s.release()
    core.clear_prefix_cache()
    assert core.num_free_pages == core.num_total_pages


# ---------------- PrefixCache / BlockManager 淘汰 ----------------

def _publish_pages(cache: PrefixCache, bm: BlockManager, tokens_list: list[list[int]],
                   domain="default"):
    keys = []
    parent = cache.root_key(domain)
    for tokens in tokens_list:
        page = bm.allocate()
        key = cache.publish(domain, parent, tokens, page)
        bm.free(page)  # 请求释放，缓存索引仍持有 -> evictable
        keys.append(key)
        parent = key
    return keys


def _page_tokens(n: int, page_size: int = 4):
    return [list(range(i * page_size, (i + 1) * page_size)) for i in range(n)]


@pytest.mark.parametrize("policy", ["fifo", "lru", "cost"])
def test_eviction_policies(policy):
    bm = BlockManager(num_pages=3, page_size=4)
    cache = PrefixCache(bm, policy=policy, model_tag="m")
    tokens = _page_tokens(3)
    keys = _publish_pages(cache, bm, tokens)
    assert cache.resident_pages == 3 and bm.num_free_pages == 0

    if policy == "lru":
        # 命中第 1 页使其最近使用；LRU 应淘汰第 2 页
        cache.match(tokens[0] + [99], domain="default")
        expected = keys[1]
    elif policy == "fifo":
        cache.match(tokens[0] + [99], domain="default")
        expected = keys[0]
    else:
        cache.match(tokens[0] + [99], domain="default")
        cache.match(tokens[0] + [99], domain="default")  # page0 hits=2
        cache.entries[keys[2]].hits = 2
        expected = keys[1]  # p1 hits=0，最先淘汰

    page = bm.allocate()  # 池空，触发淘汰
    assert expected not in cache.entries
    assert cache.resident_pages == 2
    assert bm.num_evictable_pages == 2 and bm.num_free_pages == 0
    bm.free(page)


def test_pinned_page_is_not_evicted_and_version_advances():
    bm = BlockManager(num_pages=1, page_size=4)
    cache = PrefixCache(bm, policy="lru", model_tag="m")
    page = bm.allocate()
    tokens = _page_tokens(1)[0]
    key = cache.publish("default", cache.root_key("default"), tokens, page)
    before_version = bm.version(page)
    with pytest.raises(Exception):
        bm.allocate()  # 页仍被请求引用，不可淘汰

    bm.free(page)  # 请求引用归零，只剩缓存引用 -> evictable
    assert cache.resident_pages == 1
    new_page = bm.allocate()  # 触发淘汰后复用同一页
    assert new_page == page
    assert key not in cache.entries
    assert bm.version(new_page) != before_version
    assert cache.resident_pages == 0
    bm.free(new_page)
    assert bm.num_free_pages == 1


def test_clear_cache_releases_all_refs():
    bm = BlockManager(num_pages=8, page_size=4)
    cache = PrefixCache(bm, policy="lru", model_tag="m")
    _publish_pages(cache, bm, _page_tokens(3))
    held = bm.allocate()
    bm.pin_cache(held)
    bm.free(held)  # held 页缓存但未发布
    assert bm.num_available_pages == 8 - cache.resident_pages + cache.resident_pages
    cache.clear()
    # 清理后发布页回到 free；held 页仍由缓存引用持有（未发布，需手动 unpin）
    bm.unpin_cache(held)
    assert bm.num_free_pages == 8


# ---------------- Scheduler 集成 ----------------

def test_scheduler_reuses_cached_prefix(tmp_path):
    core = _core(tmp_path, "lru", num_pages=32)
    sched = Scheduler(core, max_batch_size=2, max_model_len=64)
    ids = _ids(14)

    r1 = sched.submit("a", ids, max_tokens=2)
    while sched.waiting or sched.running or sched.prefilling:
        sched.step()
    assert r1.metrics.finish_reason == "length"
    assert r1.metrics.prefix_tokens == 0
    assert core.num_evictable_pages == 3

    r2 = sched.submit("b", ids, max_tokens=2)
    while sched.waiting or sched.running or sched.prefilling:
        sched.step()
    assert r2.metrics.finish_reason == "length"
    assert r2.metrics.prefix_tokens == 12
    assert r2.out_ids == r1.out_ids
    assert core.prefix_cache.stats["reused_tokens"] == 12
    assert sched.summary()["kv"]["evictable_pages"] == 3

    core.clear_prefix_cache()
    assert core.num_free_pages == core.num_total_pages == 32


def test_scheduler_fixed_chunked_reuses_prefix(tmp_path):
    core = _core(tmp_path, "lru", num_pages=32)
    sched = Scheduler(
        core, max_batch_size=2, max_model_len=64, schedule="fixed",
        step_cap=1024, chunk_cap=4, prefill_budget=128,
    )
    ids = _ids(14)
    r1 = sched.submit("a", ids, max_tokens=1)
    while sched.waiting or sched.running or sched.prefilling:
        sched.step()
    assert r1.out_ids

    r2 = sched.submit("b", ids, max_tokens=1)
    while sched.waiting or sched.running or sched.prefilling:
        sched.step()
    assert r2.metrics.prefix_tokens == 12
    assert r2.prefill_cursor == len(ids)
    assert r2.out_ids == r1.out_ids
    assert sched.reserved == {}
    core.clear_prefix_cache()
    assert core.num_free_pages == core.num_total_pages == 32



def test_tokenizer_version_included_in_cache_keys(tmp_path):
    model = _model_dir(tmp_path)
    (tmp_path / "tokenizer.json").write_text('{"version": 1}', encoding="utf8")

    c1 = ModelCore(EngineConfig(str(model), page_size=4, num_pages=16, prefix_cache="lru"))
    c1b = ModelCore(EngineConfig(str(model), page_size=4, num_pages=16, prefix_cache="lru"))
    c2 = ModelCore(EngineConfig(
        str(model), page_size=4, num_pages=16, prefix_cache="lru", tokenizer_version="tok-v2",
    ))
    assert c1.prefix_cache.cache_version == c1b.prefix_cache.cache_version
    assert c1.prefix_cache.cache_version != c2.prefix_cache.cache_version

    (tmp_path / "tokenizer.json").write_text('{"version": 2}', encoding="utf8")
    c3 = ModelCore(EngineConfig(str(model), page_size=4, num_pages=16, prefix_cache="lru"))
    assert c3.prefix_cache.cache_version != c1.prefix_cache.cache_version

    # 同一 PrefixCache 中 tokenizer/cache 版本变化后，旧键不再命中
    bm = BlockManager(8, 4)
    cache = PrefixCache(bm, policy="lru", model_tag="m", cache_version="tok-v1")
    page = bm.allocate()
    page_tokens = [1, 2, 3, 4]
    query = page_tokens + [5]
    cache.publish("default", cache.root_key("default"), page_tokens, page)
    bm.free(page)
    assert cache.match(query, update=False)[2] == 4
    cache.cache_version = "tok-v2"
    assert cache.match(query, update=False)[2] == 0
