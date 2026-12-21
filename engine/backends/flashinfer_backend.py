"""FlashInfer 可选后端（延迟导入；未安装/未接入时启动失败）。"""

from __future__ import annotations

from .base import AttentionBackend, BackendUnavailable


class FlashInferBackend(AttentionBackend):
    name = "flashinfer"

    def __init__(self) -> None:
        try:
            import flashinfer  # noqa: F401
        except ImportError as exc:
            raise BackendUnavailable(
                "flashinfer 未安装；请安装 flashinfer 或使用 --backend torch"
            ) from exc
        raise BackendUnavailable(
            "flashinfer 后端接口尚未接入（需要按 docs/02-flashkernels.md 契约实现）"
        )

    def prefill(self, q, k, v, *, layer_idx, kv_cache, kb):  # pragma: no cover
        raise BackendUnavailable("flashinfer backend not implemented")

    def decode(self, q, k, v, *, layer_idx, kv_cache, kb):  # pragma: no cover
        raise BackendUnavailable("flashinfer backend not implemented")
