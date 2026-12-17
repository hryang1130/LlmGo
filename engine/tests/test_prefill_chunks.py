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
