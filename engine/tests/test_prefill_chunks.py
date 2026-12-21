"""验证分块前向、跨页缓存、尾部采样及释放。"""
import pytest
import torch

from engine.cache import BlockManager, KVCache, SequenceKV
from engine.models.qwen3 import Qwen3ForCausalLM


@pytest.mark.parametrize("chunk", [1, 3, 4, 7, 32])
def test_prefill_chunks(chunk):
    torch.manual_seed(17)
    cfg = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=2, head_dim=8,
               vocab_size=64, max_position_embeddings=64, rms_norm_eps=1e-6,
               tie_word_embeddings=False)
    model = Qwen3ForCausalLM(cfg).eval()
    pool = BlockManager(12, 4)
    cache = KVCache(2, 12, 4, 2, 8)
    ids = torch.arange(1, 15)[None]

    def collect(size):
        seq = SequenceKV(pool)
        pieces = [model(block, cache, [seq]) for block in ids.split(size, dim=1)]
        for token in (18, 11, 9):
            pieces.append(model(torch.tensor([[token]]), cache, [seq], mode="decode"))
        assert seq.num_tokens == 17
        result = [torch.cat(pieces, dim=1)]
        for layer in range(2):
            result.extend(cache.gather(layer, seq.block_table, seq.num_tokens))
        seq.release()
        assert pool.num_free_pages == pool.num_pages
        return result

    expected = collect(32)
    cache.k.fill_(17)
    cache.v.fill_(-19)
    for x, y in zip(collect(chunk), expected):
        torch.testing.assert_close(x, y, rtol=1e-4, atol=1e-5)


def _small_cfg(**overrides):
    cfg = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
               num_attention_heads=4, num_key_value_heads=2, head_dim=8,
               vocab_size=64, max_position_embeddings=1024, rms_norm_eps=1e-6,
               tie_word_embeddings=False)
    cfg.update(overrides)
    return cfg


def test_logits_to_keep_matches_full():
    torch.manual_seed(17)
    cfg = _small_cfg()
    model = Qwen3ForCausalLM(cfg).eval()
    ids = torch.arange(1, 15)[None]

    def run(keep):
        bm = BlockManager(12, 4)
        cache = KVCache(2, 12, 4, 2, 8)
        seq = SequenceKV(bm)
        out = model(ids, cache, [seq], logits_to_keep=keep)
        seq.release()
        assert bm.num_free_pages == bm.num_pages
        return out

    full = run(None)
    assert full.shape == (1, 14, cfg["vocab_size"])
    assert run(0) is None
    last = run(1)
    assert last.shape == (1, 1, cfg["vocab_size"])
    torch.testing.assert_close(last[:, 0], full[:, -1], rtol=1e-4, atol=1e-5)
    last3 = run(3)
    assert last3.shape == (1, 3, cfg["vocab_size"])
    torch.testing.assert_close(last3, full[:, -3:], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("prefix_attention", ["padded", "split"])
@pytest.mark.parametrize("length,chunk", [
    (1, 1), (255, 127), (256, 127), (257, 256), (513, 512), (513, 127),
])
def test_prefill_prefix_matches_full_across_pages(length, chunk, prefix_attention):
    torch.manual_seed(17)
    cfg = _small_cfg()
    model = Qwen3ForCausalLM(cfg, prefix_attention=prefix_attention).eval()
    ids = torch.randint(0, cfg["vocab_size"], (1, length),
                        generator=torch.Generator().manual_seed(123))

    def collect_full():
        bm = BlockManager(200, 16)
        cache = KVCache(2, 200, 16, 2, 8)
        seq = SequenceKV(bm)
        out = model(ids, cache, [seq])
        last = out[:, -1].clone()
        kv = [cache.gather(layer, seq.block_table, seq.num_tokens) for layer in range(2)]
        seq.release()
        assert bm.num_free_pages == bm.num_pages
        return last, kv

    def collect_split():
        bm = BlockManager(200, 16)
        cache = KVCache(2, 200, 16, 2, 8)
        seq = SequenceKV(bm)
        last = None
        for start in range(0, length, chunk):
            part = ids[:, start:start+chunk]
            is_last = start + part.shape[1] >= length
            out = model(part, cache, [seq], logits_to_keep=1 if is_last else 0)
            if is_last:
                assert out.shape == (1, 1, cfg["vocab_size"])
                last = out[:, 0]
            else:
                assert out is None
        assert seq.num_tokens == length
        kv = [cache.gather(layer, seq.block_table, seq.num_tokens) for layer in range(2)]
        seq.release()
        assert bm.num_free_pages == bm.num_pages
        return last, kv

    expected_logits, expected_kv = collect_full()
    got_logits, got_kv = collect_split()
    torch.testing.assert_close(got_logits, expected_logits, rtol=1e-4, atol=1e-5)
    for (k, v), (ek, ev) in zip(got_kv, expected_kv):
        torch.testing.assert_close(k, ek, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(v, ev, rtol=1e-4, atol=1e-5)


def test_model_core_prefill_chunk(tmp_path):
    import json

    from safetensors.torch import save_file

    from engine.config import EngineConfig
    from engine.core import ModelCore

    torch.manual_seed(17)
    cfg = _small_cfg(max_position_embeddings=128)
    (tmp_path / "config.json").write_text(json.dumps(cfg), encoding="utf8")
    save_file(Qwen3ForCausalLM(cfg).state_dict(), str(tmp_path / "model.safetensors"))
    core = ModelCore(EngineConfig(str(tmp_path), page_size=4, num_pages=32))

    ids = list(range(1, 20))
    seq_full = core.new_seq()
    full = core.prefill(seq_full, ids)
    seq_full.release()
    assert core.num_free_pages == core.num_total_pages

    seq = core.new_seq()
    outputs = []
    for start in range(0, len(ids), 7):
        part = ids[start:start+7]
        outputs.append(
            core.prefill_chunk(seq, part, is_last=(start + len(part) >= len(ids)))
        )
    assert all(out is None for out in outputs[:-1])
    assert outputs[-1] is not None
    torch.testing.assert_close(outputs[-1], full, rtol=1e-4, atol=1e-5)
    seq.release()
    assert core.num_free_pages == core.num_total_pages
