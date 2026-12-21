"""M2 可插拔后端：Torch 参考路径、不可用后端快速失败、单层单次 KV 写入。"""
from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from engine.backends import BackendUnavailable, load_backend
from engine.cache import BlockManager, KVCache, SequenceKV
from engine.config import EngineConfig
from engine.core import ModelCore
from engine.models.qwen3 import Qwen3ForCausalLM

CFG = dict(
    hidden_size=32, intermediate_size=64, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
    vocab_size=64, max_position_embeddings=256, rms_norm_eps=1e-6,
    tie_word_embeddings=False,
)


def _model_dir(tmp_path):
    torch.manual_seed(17)
    (tmp_path / "config.json").write_text(json.dumps(CFG), encoding="utf8")
    save_file(Qwen3ForCausalLM(CFG).state_dict(), str(tmp_path / "model.safetensors"))
    return tmp_path


def test_torch_backend_selected_and_matches_default(tmp_path):
    path = _model_dir(tmp_path)
    default_core = ModelCore(EngineConfig(str(path), page_size=4, num_pages=16))
    torch_core = ModelCore(EngineConfig(
        str(path), page_size=4, num_pages=16, backend="torch",
        kv_cache_dtype="bf16", cuda_graph="off",
    ))
    assert default_core.backend.name == "torch"
    assert torch_core.backend.name == "torch"
    ids = list(range(1, 13))
    a = default_core.new_seq()
    b = torch_core.new_seq()
    la = default_core.prefill(a, ids)
    lb = torch_core.prefill(b, ids)
    torch.testing.assert_close(la, lb)
    a.release()
    b.release()
    assert default_core.num_free_pages == default_core.num_total_pages
    assert torch_core.num_free_pages == torch_core.num_total_pages


@pytest.mark.parametrize("name", ["flashinfer", "flashkernels"])
def test_unavailable_backends_fail_fast(tmp_path, name):
    with pytest.raises(BackendUnavailable) as info:
        load_backend(name)
    assert name in str(info.value)
    # 未加载模型就应先失败（模型路径不存在也可验证）
    with pytest.raises(BackendUnavailable):
        ModelCore(EngineConfig(str(tmp_path / "missing"), backend=name))


def test_unsupported_backend_flags_fail_fast(tmp_path):
    with pytest.raises(BackendUnavailable):
        load_backend("torch", EngineConfig(str(tmp_path), kv_cache_dtype="fp8_e4m3fn"))
    with pytest.raises(BackendUnavailable):
        load_backend("torch", EngineConfig(str(tmp_path), cuda_graph="decode"))
    with pytest.raises(BackendUnavailable):
        load_backend("unknown-backend")


def test_single_kv_write_per_layer_via_backend():
    torch.manual_seed(17)
    model = Qwen3ForCausalLM(CFG, backend=load_backend("torch"))
    cache = KVCache(2, 8, 4, 2, 8)
    seq = SequenceKV(BlockManager(8, 4))
    calls: list[int] = []
    original = cache.write

    def counted(layer_idx, *args, **kwargs):
        calls.append(layer_idx)
        return original(layer_idx, *args, **kwargs)

    cache.write = counted  # type: ignore[method-assign]
    ids = torch.randint(0, 64, (1, 5))
    logits = model(ids, cache, [seq], "prefill")
    assert logits.shape == (1, 5, 64)
    assert calls == [0, 1]  # 每层恰好写一次
    calls.clear()
    model(torch.tensor([[1]]), cache, [seq], "decode")
    assert calls == [0, 1]
    assert seq.num_tokens == 6
    seq.release()
    assert cache.k.shape[1] == 8
