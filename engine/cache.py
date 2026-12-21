"""分页 KV 池与块管理。

布局约定（与 doc 03 一致）：
- k_cache / v_cache 形状 [num_layers, num_pages, page_size, num_kv_heads, head_dim]
- 逻辑 token 位置 t 的物理槽 slot = page_id * page_size + offset，
  其中 page_id = block_table[t // page_size]，offset = t % page_size
- BlockManager 只管页的分配/释放/引用计数，不知道序列；
  SequenceKV 管单条序列的 block table 与已写入 token 数。
"""

from __future__ import annotations

import torch


class KVPoolExhausted(RuntimeError):
    pass


class BlockManager:
    """页分配器：区分请求引用（pinned）与缓存索引引用（可淘汰）。

    账目不变量：free + evictable + pinned = num_pages。
    - 请求持有引用时页面 pinned，不可淘汰；
    - 请求释放后若缓存索引仍持有引用，页面转为 evictable；
    - 缓存淘汰先移除索引引用，请求/缓存引用都归零后才回到 free；
    - 页号复用时 version 递增，旧缓存条目可通过 version 检测失效。
    """

    def __init__(self, num_pages: int, page_size: int) -> None:
        if num_pages <= 0 or page_size <= 0:
            raise ValueError("num_pages 和 page_size 必须为正")
        self.num_pages = num_pages
        self.page_size = page_size
        self._free: list[int] = list(range(num_pages - 1, -1, -1))  # 栈顶是 0
        self._refcount: list[int] = [0] * num_pages       # 请求引用
        self._cache_ref: list[int] = [0] * num_pages      # 缓存索引引用
        self._version: list[int] = [0] * num_pages
        self._evictor = None  # callable() -> bool，池空时回调

    def set_evictor(self, evictor) -> None:
        self._evictor = evictor

    def allocate(self) -> int:
        while not self._free and self._evictor is not None and self._evictor():
            pass
        if not self._free:
            raise KVPoolExhausted("KV 页池耗尽")
        page = self._free.pop()
        assert self._refcount[page] == 0 and self._cache_ref[page] == 0
        self._refcount[page] = 1
        return page

    def incref(self, page: int) -> None:
        self._check(page)
        assert self._refcount[page] > 0 or self._cache_ref[page] > 0, "不能引用已释放的页"
        self._refcount[page] += 1

    def free(self, page: int) -> None:
        self._check(page)
        assert self._refcount[page] > 0, "重复释放页"
        self._refcount[page] -= 1
        if self._refcount[page] == 0 and self._cache_ref[page] == 0:
            self._release_to_free(page)

    def pin_cache(self, page: int) -> None:
        """缓存索引持有页面引用（发布整页时调用）。"""
        self._check(page)
        assert self._refcount[page] > 0 or self._cache_ref[page] > 0, "不能缓存已释放的页"
        self._cache_ref[page] += 1

    def unpin_cache(self, page: int) -> None:
        self._check(page)
        assert self._cache_ref[page] > 0, "重复释放缓存引用"
        self._cache_ref[page] -= 1
        if self._refcount[page] == 0 and self._cache_ref[page] == 0:
            self._release_to_free(page)

    def is_evictable(self, page: int) -> bool:
        self._check(page)
        return self._refcount[page] == 0 and self._cache_ref[page] > 0

    def is_cached(self, page: int) -> bool:
        self._check(page)
        return self._cache_ref[page] > 0

    def version(self, page: int) -> int:
        self._check(page)
        return self._version[page]

    def _release_to_free(self, page: int) -> None:
        self._version[page] += 1
        self._free.append(page)

    @property
    def num_free_pages(self) -> int:
        return len(self._free)

    @property
    def num_evictable_pages(self) -> int:
        return sum(
            1 for p in range(self.num_pages)
            if self._refcount[p] == 0 and self._cache_ref[p] > 0
        )

    @property
    def num_available_pages(self) -> int:
        return self.num_free_pages + self.num_evictable_pages

    def pages_for(self, num_tokens: int) -> int:
        """容纳 num_tokens 个 token 需要的总页数（准入控制用）。"""
        return -(-num_tokens // self.page_size)

    def _check(self, page: int) -> None:
        if not 0 <= page < self.num_pages:
            raise IndexError(f"非法页号 {page}")


class KVCache:
    """全层共享的物理 KV 池。"""

    def __init__(
        self,
        num_layers: int,
        num_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.num_layers = num_layers
        self.page_size = page_size
        shape = (num_layers, num_pages, page_size, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)

    def write(
        self,
        layer_idx: int,
        slot_mapping: torch.Tensor,  # [n] 物理槽号，-1 表示补齐行跳过
        k: torch.Tensor,  # [n, num_kv_heads, head_dim]
        v: torch.Tensor,
    ) -> None:
        """把 n 个 token 的 K/V 写入物理槽。设备端语义：slot==-1 的行不写。"""
        valid = slot_mapping >= 0
        if not bool(valid.any()):
            return
        slots = slot_mapping[valid].long()
        page_ids = slots // self.page_size
        offsets = slots % self.page_size
        self.k[layer_idx, page_ids, offsets] = k[valid].to(self.k.dtype)
        self.v[layer_idx, page_ids, offsets] = v[valid].to(self.v.dtype)

    def gather(
        self,
        layer_idx: int,
        block_table: list[int] | torch.Tensor,
        num_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """按 block table 顺序取出前 num_tokens 个 token 的 K/V。

        返回 [num_tokens, num_kv_heads, head_dim]。M0 用 gather 实现，
        M2 后由融合 kernel / paged attention 直接在页上读。
        block_table 可以是 Python 列表，也可以是已搬到设备的张量（每层复用）。
        """
        if isinstance(block_table, torch.Tensor):
            pages = block_table.to(device=self.k.device, dtype=torch.long)
        else:
            pages = torch.tensor(block_table, dtype=torch.long, device=self.k.device)
        k = self.k[layer_idx, pages].reshape(-1, *self.k.shape[3:])[:num_tokens]
        v = self.v[layer_idx, pages].reshape(-1, *self.v.shape[3:])[:num_tokens]
        return k, v

    def gather_batched(
        self,
        layer_idx: int,
        block_tables: torch.Tensor,  # [B, P] 每条序列自己的页表
        seq_lens: torch.Tensor,  # [B] 各序列有效 token 数（含本步）
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """批量 gather：返回 [B, Lmax, num_kv_heads, head_dim]，超出 seq_lens 的位置是脏数据，
        由调用方用 attention mask 屏蔽（M1 的正确性优先路径；M2 换 paged attention 内核）。"""
        ps = self.page_size
        max_pages = int((int(seq_lens.max()) + ps - 1) // ps)
        bt = block_tables[:, :max_pages]
        k = self.k[layer_idx][bt]  # [B, P, page_size, H, D]
        v = self.v[layer_idx][bt]
        k = k.reshape(k.shape[0], -1, *self.k.shape[3:])
        v = v.reshape(v.shape[0], -1, *self.v.shape[3:])
        return k, v


class SequenceKV:
    """单条序列的页表与写入游标。"""

    def __init__(self, manager: BlockManager) -> None:
        self.manager = manager
        self.block_table: list[int] = []
        self.num_tokens = 0  # 已写入 KV 的 token 数
        self.token_ids: list[int] = []  # 与 num_tokens 对齐的 token id（前缀缓存发布用）
        self.page_keys: list[str] = []  # 已命中/已发布的整页前缀键
        self.domain: str = "default"

    def ensure_capacity(self, total_tokens: int) -> None:
        need_pages = -(-total_tokens // self.manager.page_size)  # ceil
        while len(self.block_table) < need_pages:
            self.block_table.append(self.manager.allocate())

    def append_slots(self, n: int) -> torch.Tensor:
        """为接下来 n 个 token 返回它们的物理 slot，并按需分配新页。"""
        self.ensure_capacity(self.num_tokens + n)
        ps = self.manager.page_size
        slots = []
        for t in range(self.num_tokens, self.num_tokens + n):
            slots.append(self.block_table[t // ps] * ps + t % ps)
        self.num_tokens += n
        return torch.tensor(slots, dtype=torch.long)

    def release(self) -> None:
        for page in self.block_table:
            self.manager.free(page)
        self.block_table = []
        self.num_tokens = 0
        self.token_ids = []
        self.page_keys = []
