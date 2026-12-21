"""FlashKernels（项目二）可选后端：按 docs/02-flashkernels.md 契约延迟导入。

在项目二接口尚未提供时，本模块保证选择该后端会在启动阶段明确失败，
而不会静默回退到 Torch 路径。
"""

from __future__ import annotations

from .base import AttentionBackend, BackendUnavailable


class FlashKernelsBackend(AttentionBackend):
    name = "flashkernels"

    def __init__(self) -> None:
        try:
            import flashkernels  # noqa: F401
        except ImportError as exc:
            raise BackendUnavailable(
                "flashkernels 未安装；请安装项目二运行时或使用 --backend torch"
            ) from exc
        raise BackendUnavailable(
            "flashkernels 后端接口尚未接入（需要 docs/02-flashkernels.md 的 K2/K4/K5 契约）"
        )

    def prefill(self, q, k, v, *, layer_idx, kv_cache, kb):  # pragma: no cover
        raise BackendUnavailable("flashkernels backend not implemented")

    def decode(self, q, k, v, *, layer_idx, kv_cache, kb):  # pragma: no cover
        raise BackendUnavailable("flashkernels backend not implemented")
