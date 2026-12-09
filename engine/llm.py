"""单请求推理入口（M0）。

连续批与调度器在 M1/M3 加入；这里先保证 prefill + 逐 token decode
的分页 KV 路径正确，并提供逐 token 流式输出与每步 logits 钩子
（对齐脚本用）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch

from .cache import BlockManager, KVCache, SequenceKV
from .config import EngineConfig
from .models import Qwen3ForCausalLM


@dataclass
class SamplingParams:
    max_tokens: int = 32
    temperature: float = 0.0  # 0 = 贪心


class LLM:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.model = Qwen3ForCausalLM.from_pretrained(
            config.model_path, device=config.device, dtype=config.dtype
        )
        cfg = self.model.cfg
        self.blocks = BlockManager(config.num_pages, config.page_size)
        self.kv_cache = KVCache(
            cfg["num_hidden_layers"],
            config.num_pages,
            config.page_size,
            cfg["num_key_value_heads"],
            cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]),
            device=config.device,
            dtype=config.dtype,
        )
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(config.model_path)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        sampling: SamplingParams | None = None,
        logits_hook=None,  # callable(step_idx, logits[1, vocab])，对齐脚本用
    ) -> Iterator[int]:
        """贪心生成，逐 token yield token_id。结束后释放 KV 页。"""
        sampling = sampling or SamplingParams()
        ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.config.device)
        if ids.shape[1] + sampling.max_tokens > self.config.kv_capacity_tokens:
            raise ValueError("超出 KV 池容量")
        seq_kv = SequenceKV(self.blocks)
        try:
            positions = torch.arange(ids.shape[1], device=self.config.device).unsqueeze(0)
            logits = self.model(ids, positions, self.kv_cache, seq_kv, is_prefill=True)
            if logits_hook:
                logits_hook(0, logits)
            next_id = int(logits[0].argmax(-1))
            yield next_id
            past = ids.shape[1]
            for step in range(1, sampling.max_tokens):
                if next_id == self.tokenizer.eos_token_id:
                    break
                cur = torch.tensor([[next_id]], device=self.config.device)
                pos = torch.tensor([[past]], device=self.config.device)
                logits = self.model(cur, pos, self.kv_cache, seq_kv, is_prefill=False)
                if logits_hook:
                    logits_hook(step, logits)
                next_id = int(logits[0].argmax(-1))
                past += 1
                yield next_id
        finally:
            seq_kv.release()
