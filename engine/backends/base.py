"""推理后端接口：Qwen3Attention 在 Q/K/V 投影、QK-Norm、RoPE 之后接入后端。

默认 Torch 后端走 SDPA + 分页 gather；FlashInfer / FlashKernels 属于可选后端，
按配置延迟导入，不可用时在启动阶段明确失败（不做静默回退）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch


class BackendUnavailable(RuntimeError):
    """请求的推理后端不可用或尚未接入。"""


class AttentionBackend(ABC):
    name: str = ""
    supported_kv_cache_dtypes: frozenset[str] = frozenset({"bf16"})
    supported_cuda_graph: frozenset[str] = frozenset({"off"})

    def validate(self, config: Any) -> None:
        dtype = getattr(config, "kv_cache_dtype", "bf16")
        graph = getattr(config, "cuda_graph", "off")
        if dtype not in self.supported_kv_cache_dtypes:
            raise BackendUnavailable(
                f"后端 {self.name} 不支持 kv_cache_dtype={dtype}，"
                f"支持: {sorted(self.supported_kv_cache_dtypes)}"
            )
        if graph not in self.supported_cuda_graph:
            raise BackendUnavailable(
                f"后端 {self.name} 不支持 cuda_graph={graph}，"
                f"支持: {sorted(self.supported_cuda_graph)}"
            )

    @abstractmethod
    def prefill(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        *, layer_idx: int, kv_cache: Any, kb: Any,
    ) -> torch.Tensor:
        """写入当前 prefill 块并返回 attention 输出 [B, T, Hq, D]。"""

    @abstractmethod
    def decode(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
        *, layer_idx: int, kv_cache: Any, kb: Any,
    ) -> torch.Tensor:
        """写入当前 decode token 并返回 attention 输出 [B, 1, Hq, D]。"""
