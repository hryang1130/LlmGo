"""多轮前缀复用：完整页哈希链、隔离域、LRU/FIFO/成本淘汰。

约定（docs/01-llmgo-serving.md 第 5 节）：
- 只缓存所有层都写完的完整页；页键 = sha256(model_tag, cache_version, domain,
  parent_key, page token ids)，父键把页串成链，前缀匹配按页顺序进行。
- 匹配前最多复用 floor((prompt_len - 1) / page_size) 页，至少留 1 个输入 token
  计算首个 logits。
- 缓存索引持有独立引用（BlockManager._cache_ref），与请求引用分开记；只有请求
  引用归零的页才会被淘汰，淘汰后页回到 free，下次分配时 version 递增。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from .cache import BlockManager


@dataclass
class PrefixEntry:
    key: str
    page: int
    tokens: tuple[int, ...]
    version: int
    created: int
    last_used: int
    hits: int = 0


class PrefixCache:
    def __init__(
        self,
        blocks: BlockManager,
        policy: str = "lru",
        model_tag: str = "",
        cache_version: str = "v1",
        prefill_ms_per_page: float = 30.0,
        page_bytes: int | None = None,
    ) -> None:
        if policy not in ("lru", "fifo", "cost"):
            raise ValueError(f"未知前缀缓存淘汰策略: {policy}")
        self.blocks = blocks
        self.policy = policy
        self.model_tag = model_tag
        self.cache_version = cache_version
        self.prefill_ms_per_page = prefill_ms_per_page
        self.page_bytes = max(1, page_bytes if page_bytes is not None else blocks.page_size)
        self.entries: dict[str, PrefixEntry] = {}
        self._tick = 0
        self.stats = {
            "lookups": 0,
            "hit_pages": 0,
            "reused_tokens": 0,
            "publishes": 0,
            "evictions": 0,
        }
        blocks.set_evictor(self.evict_one)

    # ---------------- 键 ----------------
    @staticmethod
    def _digest(parts) -> str:
        payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def root_key(self, domain: str) -> str:
        return self._digest(["root", self.model_tag, self.cache_version, domain])

    def page_key(self, domain: str, parent_key: str, tokens: tuple[int, ...]) -> str:
        return self._digest([
            "page", self.model_tag, self.cache_version, domain, parent_key, list(tokens),
        ])

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    # ---------------- 查询 / 发布 ----------------
    def match(
        self, token_ids: list[int], domain: str = "default", update: bool = True
    ) -> tuple[list[int], list[str], int]:
        """返回 (命中页号列表, 页键列表, 命中 token 数)。

        update=False 用于准入探测，不记录命中统计也不更新 LRU 时间。
        """
        ps = self.blocks.page_size
        max_pages = max(0, (len(token_ids) - 1) // ps)
        if max_pages == 0:
            return [], [], 0
        parent = self.root_key(domain)
        pages: list[int] = []
        keys: list[str] = []
        matched = 0
        for i in range(max_pages):
            chunk = tuple(token_ids[i * ps:(i + 1) * ps])
            key = self.page_key(domain, parent, chunk)
            entry = self.entries.get(key)
            if entry is None:
                break
            if (
                entry.tokens != chunk
                or not self.blocks.is_cached(entry.page)
                or self.blocks.version(entry.page) != entry.version
            ):
                self._drop_entry(key, eviction=False)
                break
            pages.append(entry.page)
            keys.append(key)
            matched += ps
            parent = key
            if update:
                entry.hits += 1
                entry.last_used = self._next_tick()
        if update:
            self.stats["lookups"] += 1
            self.stats["hit_pages"] += len(pages)
            self.stats["reused_tokens"] += matched
        return pages, keys, matched

    def prefix_len(self, token_ids: list[int], domain: str = "default") -> int:
        """只查前缀可复用的 token 数（不改变命中统计）。"""
        return self.match(token_ids, domain, update=False)[2]

    def publish(
        self, domain: str, parent_key: str, tokens: list[int] | tuple[int, ...], page: int
    ) -> str:
        """把完整页登记进缓存索引，返回该页键；重复键保留已有条目。"""
        token_tuple = tuple(tokens)
        key = self.page_key(domain, parent_key, token_tuple)
        existing = self.entries.get(key)
        if existing is not None:
            if (
                existing.tokens == token_tuple
                and self.blocks.is_cached(existing.page)
                and self.blocks.version(existing.page) == existing.version
            ):
                return key
            self._drop_entry(key, eviction=False)
        self.blocks.pin_cache(page)
        tick = self._next_tick()
        self.entries[key] = PrefixEntry(
            key=key, page=page, tokens=token_tuple,
            version=self.blocks.version(page), created=tick, last_used=tick,
        )
        self.stats["publishes"] += 1
        return key

    # ---------------- 淘汰 ----------------
    def _drop_entry(self, key: str, eviction: bool) -> PrefixEntry | None:
        entry = self.entries.pop(key, None)
        if entry is None:
            return None
        if self.blocks.is_cached(entry.page):
            self.blocks.unpin_cache(entry.page)
        if eviction:
            self.stats["evictions"] += 1
        return entry

    def evict_one(self) -> bool:
        """淘汰一个请求引用为零的缓存页；没有可淘汰页时返回 False。"""
        candidates = [
            entry for entry in self.entries.values()
            if self.blocks.is_evictable(entry.page)
        ]
        if not candidates:
            return False
        if self.policy == "fifo":
            victim = min(candidates, key=lambda e: (e.created, e.key))
        elif self.policy == "lru":
            victim = min(candidates, key=lambda e: (e.last_used, e.created, e.key))
        else:  # cost：历史命中次数 × 估计节省 Prefill 时间 / 占用字节，最小者先淘汰
            def score(e: PrefixEntry) -> float:
                return e.hits * self.prefill_ms_per_page / self.page_bytes
            victim = min(candidates, key=lambda e: (score(e), e.created, e.key))
        self._drop_entry(victim.key, eviction=True)
        return True

    def clear(self) -> int:
        """清空索引并释放全部缓存引用，用于页账断言与测试。"""
        count = len(self.entries)
        for key in list(self.entries):
            self._drop_entry(key, eviction=False)
        return count

    # ---------------- 指标 ----------------
    @property
    def resident_pages(self) -> int:
        return len(self.entries)

    @property
    def evictable_pages(self) -> int:
        return sum(
            1 for e in self.entries.values() if self.blocks.is_evictable(e.page)
        )

    def summary(self) -> dict:
        return {
            "policy": self.policy,
            "resident_pages": self.resident_pages,
            "evictable_pages": self.evictable_pages,
            **self.stats,
        }
