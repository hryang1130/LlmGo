"""推理后端注册与延迟加载。"""

from __future__ import annotations

import importlib

from .base import AttentionBackend, BackendUnavailable

BACKEND_NAMES = ("torch", "flashinfer", "flashkernels")


def load_backend(name: str, config=None) -> AttentionBackend:
    if name not in BACKEND_NAMES:
        raise BackendUnavailable(f"未知后端: {name}，可选: {list(BACKEND_NAMES)}")
    # 按配置延迟导入：默认 torch 路径不触碰任何第三方后端依赖。
    module = importlib.import_module(f"{__name__}.{name}_backend")
    cls_name = {
        "torch": "TorchBackend",
        "flashinfer": "FlashInferBackend",
        "flashkernels": "FlashKernelsBackend",
    }[name]
    backend = getattr(module, cls_name)()
    if config is not None:
        backend.validate(config)
    return backend


__all__ = ["AttentionBackend", "BackendUnavailable", "BACKEND_NAMES", "load_backend"]
