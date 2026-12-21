from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class EngineConfig:
    model_path: str
    device: str = "cpu"
    dtype: torch.dtype = torch.float32
    page_size: int = 256  # 每页 token 数（doc 03 默认 256）
    num_pages: int = 64  # KV 池总页数，M0 单机给足；M3 起由准入控制管理
    max_model_len: int = 4096
    prefix_attention: str = "padded"  # padded | split，分块 prefill 的前缀 attention 实现
    prefix_cache: str = "off"  # off | lru | fifo | cost，多轮前缀缓存淘汰策略
    backend: str = "torch"  # torch | flashinfer | flashkernels
    kv_cache_dtype: str = "bf16"  # bf16 | fp8_e4m3fn
    cuda_graph: str = "off"  # off | decode
    tokenizer_version: str | None = None  # 前缀缓存 tokenizer 指纹（默认从模型目录文件摘要）

    @property
    def kv_capacity_tokens(self) -> int:
        return self.page_size * self.num_pages
