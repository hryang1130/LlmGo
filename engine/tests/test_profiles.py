"""baseline / optimized profile 预设与覆盖规则。"""
from __future__ import annotations

import pytest

from engine.profiles import PROFILES, resolve_profile


def test_profiles_resolve_baseline_and_optimized():
    base = resolve_profile("baseline")
    opt = resolve_profile("optimized")
    assert base["schedule"] == "naive" and base["prefix_cache"] == "off"
    assert opt["schedule"] == "fixed" and opt["prefix_cache"] == "lru"
    assert opt["chunk_cap"] == 512 and opt["prefill_budget"] == 512
    assert opt["backend"] == "torch" and opt["prefix_attention"] == "padded"
    assert "baseline" in PROFILES and "optimized" in PROFILES


def test_profile_overrides_and_validation():
    opt = resolve_profile("optimized", {"chunk_cap": 256, "prefix_cache": "cost"})
    assert opt["chunk_cap"] == 256 and opt["prefix_cache"] == "cost"
    assert resolve_profile("optimized")["chunk_cap"] == 512  # 不污染预设
    with pytest.raises(ValueError):
        resolve_profile("unknown")
