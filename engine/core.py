"""ModelCore：把模型 + 分页 KV 池 + 块管理捆成一个执行内核。

Scheduler 只依赖这里的几个能力（接口刻意做窄，方便用 FakeCore 做 CPU 单测）：
    new_seq()                   拿一条空序列（页表交给 SequenceKV）
    attach_prefix(seq, ids)     匹配并挂载前缀缓存页（无缓存时返回 0）
    prefill(seq, ids) -> logits [vocab]
    prefill_chunk(seq, ids, is_last=...)  分块 prefill，末块才返回 logits
    decode(seqs, tokens) -> logits [B, vocab]
    num_free_pages / num_available_pages / pages_needed(n)   准入与页增长预检
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .backends import BackendUnavailable, load_backend
from .cache import BlockManager, KVCache, SequenceKV
from .config import EngineConfig
from .models import Qwen3ForCausalLM
from .prefix_cache import PrefixCache


def _tokenizer_fingerprint(model_path: str, explicit: str | None = None) -> str:
    if explicit:
        return explicit
    root = Path(model_path)
    patterns = (
        "tokenizer*", "vocab.json", "merges.txt", "special_tokens_map.json",
        "added_tokens.json", "qwen.tiktoken",
    )
    files = sorted({
        f for pattern in patterns for f in root.glob(pattern) if f.is_file()
    })
    if not files:
        return "tokenizer-unknown"
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode("utf-8"))
        h.update(b"\0")
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


class ModelCore:
    def __init__(self, config: EngineConfig) -> None:
        self.config = config
        # 后端在加载权重前选定并校验：不可用时启动阶段明确失败，不静默回退。
        self.backend = load_backend(config.backend, config)
        self.model = Qwen3ForCausalLM.from_pretrained(
            config.model_path, device=config.device, dtype=config.dtype,
            prefix_attention=config.prefix_attention, backend=self.backend,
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
        self.prefix_cache: PrefixCache | None = None
        if config.prefix_cache != "off":
            if config.prefix_cache not in ("lru", "fifo", "cost"):
                raise ValueError(f"未知 prefix_cache 策略: {config.prefix_cache}")
            model_tag = hashlib.sha256(
                json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()[:16]
            dtype_tag = str(config.dtype).replace("torch.", "")
            tokenizer_tag = _tokenizer_fingerprint(
                config.model_path, getattr(config, "tokenizer_version", None)
            )
            cache_version = f"{tokenizer_tag}-{dtype_tag}-p{config.page_size}-v1"
            page_bytes = (
                2 * cfg["num_hidden_layers"] * config.page_size
                * cfg["num_key_value_heads"]
                * cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
                * torch.tensor([], dtype=config.dtype).element_size()
            )
            self.prefix_cache = PrefixCache(
                self.blocks, policy=config.prefix_cache,
                model_tag=model_tag, cache_version=cache_version,
                page_bytes=page_bytes,
            )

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
    def num_evictable_pages(self) -> int:
        return self.blocks.num_evictable_pages

    @property
    def num_available_pages(self) -> int:
        return self.blocks.num_available_pages

    @property
    def num_total_pages(self) -> int:
        return self.blocks.num_pages

    def pages_needed(self, num_tokens: int) -> int:
        return self.blocks.pages_for(num_tokens)

    # ---- 前缀缓存 ----
    def prefix_match_len(self, ids: list[int], domain: str = "default") -> int:
        if self.prefix_cache is None or len(ids) <= 1:
            return 0
        return self.prefix_cache.prefix_len(ids, domain)

    def attach_prefix(self, seq: SequenceKV, ids: list[int], domain: str = "default") -> int:
        """匹配前缀缓存并把命中页挂到新序列上，返回已复用 token 数。"""
        seq.domain = domain
        if self.prefix_cache is None or not ids or seq.block_table:
            return 0
        pages, keys, matched = self.prefix_cache.match(ids, domain, update=True)
        if not pages:
            return 0
        for page in pages:
            self.blocks.incref(page)
        seq.block_table.extend(pages)
        seq.num_tokens = matched
        seq.token_ids = list(ids[:matched])
        seq.page_keys = list(keys)
        return matched

    def clear_prefix_cache(self) -> int:
        if self.prefix_cache is None:
            return 0
        return self.prefix_cache.clear()

    def _publish_completed(self, seq: SequenceKV) -> None:
        if self.prefix_cache is None:
            return
        ps = self.blocks.page_size
        while (
            (len(seq.page_keys) + 1) * ps <= len(seq.token_ids)
            and (len(seq.page_keys) + 1) * ps <= seq.num_tokens
        ):
            i = len(seq.page_keys)
            if i >= len(seq.block_table):
                break
            tokens = seq.token_ids[i * ps:(i + 1) * ps]
            parent = seq.page_keys[i - 1] if i > 0 else self.prefix_cache.root_key(seq.domain)
            key = self.prefix_cache.publish(seq.domain, parent, tokens, seq.block_table[i])
            seq.page_keys.append(key)

    @torch.no_grad()
    def prefill_chunk(
        self, seq: SequenceKV, ids: list[int], *, is_last: bool = True,
        domain: str | None = None,
    ) -> torch.Tensor | None:
        """追加一个 prefill 块；只在末块计算并返回末位置 logits [vocab]。"""
        if domain is not None:
            seq.domain = domain
        ids_t = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits = self.model(
            ids_t, self.kv_cache, [seq], mode="prefill",
            logits_to_keep=1 if is_last else 0,
        )
        seq.token_ids.extend(ids)
        self._publish_completed(seq)
        if logits is None:
            return None
        return logits[0, -1]

    @torch.no_grad()
    def prefill(
        self, seq: SequenceKV, ids: list[int], domain: str | None = None
    ) -> torch.Tensor:
        logits = self.prefill_chunk(seq, ids, is_last=True, domain=domain)
        assert logits is not None
        return logits

    @torch.no_grad()
    def decode(self, seqs: list[SequenceKV], tokens: list[int]) -> torch.Tensor:
        assert len(seqs) == len(tokens)
        ids_t = torch.tensor([[t] for t in tokens], dtype=torch.long, device=self.device)
        logits = self.model(ids_t, self.kv_cache, seqs, mode="decode")
        for seq, token in zip(seqs, tokens):
            if len(seq.token_ids) == seq.num_tokens - 1:
                seq.token_ids.append(token)
                self._publish_completed(seq)
        return logits[:, -1]
