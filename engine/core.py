"""ModelCore：把模型 + 分页 KV 池 + 块管理捆成一个执行内核。

Scheduler 只依赖这里的四个能力（接口刻意做窄，方便用 FakeCore 做 CPU 单测）：
    new_seq()                   拿一条空序列（页表交给 SequenceKV）
    prefill(seq, ids) -> logits [vocab]
    decode(seqs, tokens) -> logits [B, vocab]
    num_free_pages / pages_needed(n)   准入控制与页增长预检
"""

from __future__ import annotations

import torch

from .cache import BlockManager, KVCache, SequenceKV
from .config import EngineConfig
from .models import Qwen3ForCausalLM


class ModelCore:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        self.model = Qwen3ForCausalLM.from_pretrained(
            config.model_path, device=config.device, dtype=config.dtype,
            prefix_attention=config.prefix_attention,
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
        self.device = torch.device(config.device)
        self._tokenizer = None

    # ---- 分词器（延迟加载：单测/内核诊断不需要）----
    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            # 强制离线：词表已在下载阶段落入本地，禁止联网补拉（会卡死）。
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_path, local_files_only=True
            )
        return self._tokenizer

    # ---- 调度器接口 ----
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

    @torch.no_grad()
    def prefill_chunk(
        self, seq: SequenceKV, ids: list[int], *, is_last: bool = True
    ) -> torch.Tensor | None:
        """追加一个 prefill 块；只在末块计算并返回末位置 logits [vocab]。"""
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits = self.model(
            ids_t, self.kv_cache, [seq], mode="prefill",
            logits_to_keep=1 if is_last else 0,
        )
        if logits is None:
            return None
        return logits[0, -1]

    @torch.no_grad()
    def prefill(self, seq: SequenceKV, ids: list[int]) -> torch.Tensor:
        logits = self.prefill_chunk(seq, ids, is_last=True)
        assert logits is not None
        return logits

    @torch.no_grad()
    def decode(self, seqs: list[SequenceKV], tokens: list[int]) -> torch.Tensor:
        assert len(seqs) == len(tokens)
        ids_t = torch.tensor([[t] for t in tokens], dtype=torch.long, device=self.device)
        logits = self.model(ids_t, self.kv_cache, seqs, mode="decode")
        return logits[:, -1]
