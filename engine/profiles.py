"""两个可运行版本的固化配置：baseline（M1 基线）与 optimized（新推理引擎）。"""

from __future__ import annotations

PROFILES: dict[str, dict] = {
    "baseline": {
        "schedule": "naive",
        "step_cap": 2048,
        "chunk_cap": 512,
        "prefill_budget": 512,
        "prefix_attention": "padded",
        "prefix_cache": "off",
        "backend": "torch",
        "kv_cache_dtype": "bf16",
        "cuda_graph": "off",
        "queue_policy": "fifo",
        "max_preemptions": 3,
    },
    "optimized": {
        "schedule": "fixed",
        "step_cap": 2048,
        "chunk_cap": 512,
        "prefill_budget": 512,
        "prefix_attention": "padded",
        "prefix_cache": "lru",
        "backend": "torch",
        "kv_cache_dtype": "bf16",
        "cuda_graph": "off",
        "queue_policy": "fifo",
        "max_preemptions": 3,
    },
}


def resolve_profile(profile: str, overrides: dict | None = None) -> dict:
    if profile not in PROFILES:
        raise ValueError(f"未知 profile: {profile}，可选: {sorted(PROFILES)}")
    settings = dict(PROFILES[profile])
    for key, value in (overrides or {}).items():
        if value is not None:
            settings[key] = value
    return settings
