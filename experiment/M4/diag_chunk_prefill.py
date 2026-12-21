"""分块 Prefill 诊断脚本：拆分 gather、mask SDPA、线性层与 lm_head 的耗时。

脚本只做计时分析，不写入正式结果包；用于定位 512 分块比整段 2048 慢的原因。
用法：
  python -m experiment.M4.diag_chunk_prefill --model models/Qwen3-0.6B
  python -m experiment.M4.diag_chunk_prefill          # 默认从魔搭下载 Qwen3-0.6B
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from engine.config import EngineConfig
from engine.core import ModelCore
from engine.layers import prefix_chunk_attention, sdpa_attention


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _time_ms(fn, device: torch.device, warmup: int = 2, repeat: int = 5) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    samples: list[float] = []
    for _ in range(repeat):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            t0 = time.perf_counter()
            fn()
            _sync(device)
            samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


@torch.inference_mode()
def _chunk_times(
    core: ModelCore, ids: list[int], chunk: int, device: torch.device, repeat: int
) -> list[float]:
    rows: list[list[float]] = []
    for _ in range(repeat):
        seq = core.new_seq()
        try:
            per_chunk: list[float] = []
            for start in range(0, len(ids), chunk):
                part = ids[start:start + chunk]
                is_last = start + len(part) >= len(ids)
                if device.type == "cuda":
                    s = torch.cuda.Event(enable_timing=True)
                    e = torch.cuda.Event(enable_timing=True)
                    s.record()
                    core.prefill_chunk(seq, part, is_last=is_last)
                    e.record()
                    torch.cuda.synchronize()
                    per_chunk.append(s.elapsed_time(e))
                else:
                    t0 = time.perf_counter()
                    core.prefill_chunk(seq, part, is_last=is_last)
                    per_chunk.append((time.perf_counter() - t0) * 1000.0)
            rows.append(per_chunk)
        finally:
            seq.release()
    assert core.num_free_pages == core.num_total_pages
    width = len(rows[0])
    return [statistics.median(r[i] for r in rows) for i in range(width)]


@torch.inference_mode()
def _bench_e2e(
    core: ModelCore, ids: list[int], chunk: int, device: torch.device, repeat: int
) -> tuple[float, float, list[float]]:
    def full_once() -> None:
        seq = core.new_seq()
        try:
            core.prefill_chunk(seq, ids, is_last=True)
        finally:
            seq.release()

    def split_once() -> None:
        seq = core.new_seq()
        try:
            for start in range(0, len(ids), chunk):
                part = ids[start:start + chunk]
                is_last = start + len(part) >= len(ids)
                core.prefill_chunk(seq, part, is_last=is_last)
        finally:
            seq.release()

    full_ms = _time_ms(full_once, device, warmup=2, repeat=repeat)
    split_ms = _time_ms(split_once, device, warmup=2, repeat=repeat)
    per_chunk = _chunk_times(core, ids, chunk, device, max(2, repeat))
    assert core.num_free_pages == core.num_total_pages
    return full_ms, split_ms, per_chunk


@torch.inference_mode()
def _bench_lm_head(core: ModelCore, device: torch.device, repeat: int) -> tuple[float, float]:
    cfg = core.model.cfg
    hidden = cfg["hidden_size"]
    dtype = core.config.dtype
    x = torch.randn(1, 2048, hidden, device=device, dtype=dtype)

    def all_positions() -> None:
        core.model.lm_head(core.model.norm(x))

    def last_position() -> None:
        core.model.lm_head(core.model.norm(x[:, -1:]))

    return (
        _time_ms(all_positions, device, warmup=2, repeat=repeat),
        _time_ms(last_position, device, warmup=2, repeat=repeat),
    )


@torch.inference_mode()
def _bench_kernels(
    core: ModelCore, device: torch.device, repeat: int
) -> list[tuple[str, float]]:
    cfg = core.model.cfg
    hidden = cfg["hidden_size"]
    hq = cfg["num_attention_heads"]
    hkv = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim", hidden // hq)
    dtype = core.config.dtype
    page_size = core.config.page_size
    t_len, past = 512, 1536
    total = t_len + past
    cache = core.kv_cache
    block_table = list(range((total + page_size - 1) // page_size))
    assert len(block_table) <= cache.k.shape[1], "诊断页表超出 KV 池"

    pages = torch.tensor(block_table, dtype=torch.long, device=device)
    q = torch.randn(1, t_len, hq, head_dim, device=device, dtype=dtype)
    k = torch.randn(1, total, hkv, head_dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    mask = (torch.arange(total, device=device)[None, :]
            <= torch.arange(past, total, device=device)[:, None])[None]

    def build_mask() -> torch.Tensor:
        return (torch.arange(total, device=device)[None, :]
                <= torch.arange(past, total, device=device)[:, None])[None]

    def masked_gqa():
        return sdpa_attention(q, k, v, causal=False, attn_mask=mask)

    def masked_expanded():
        k_exp = k.repeat_interleave(hq // hkv, dim=2)
        v_exp = v.repeat_interleave(hq // hkv, dim=2)
        return sdpa_attention(q, k_exp, v_exp, causal=False, attn_mask=mask)

    q_pad = torch.cat([q.new_zeros((1, past, hq, head_dim)), q], dim=1)

    def padded_causal():
        return sdpa_attention(q_pad, k, v, causal=True)[:, past:]

    def current_causal():
        return sdpa_attention(q, k[:, past:], v[:, past:], causal=True)

    def split_prefix():
        return prefix_chunk_attention(q, k[:, :past], v[:, :past],
                                      k[:, past:], v[:, past:])

    rows = [
        ("gather（list 页表，单层）", _time_ms(
            lambda: cache.gather(0, block_table, total), device, 5, repeat)),
        ("gather（设备张量页表，单层）", _time_ms(
            lambda: cache.gather(0, pages, total), device, 5, repeat)),
        ("构造 bool mask", _time_ms(build_mask, device, 5, repeat)),
        ("bool-mask SDPA（GQA）", _time_ms(masked_gqa, device, 2, repeat)),
        ("bool-mask SDPA（显式扩展 GQA）", _time_ms(masked_expanded, device, 2, repeat)),
        ("padding-Q causal SDPA", _time_ms(padded_causal, device, 2, repeat)),
        ("当前块 causal SDPA", _time_ms(current_causal, device, 2, repeat)),
        ("split 前缀+当前块（手写）", _time_ms(split_prefix, device, 2, repeat)),
    ]
    return rows


def _print_profile(core: ModelCore, ids: list[int], chunk: int, device: torch.device) -> None:
    try:
        from torch.profiler import ProfilerActivity, profile
    except Exception as exc:  # noqa: BLE001
        print(f"torch.profiler 不可用：{exc}")
        return
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    with profile(activities=activities) as prof:
        seq = core.new_seq()
        try:
            for start in range(0, len(ids), chunk):
                part = ids[start:start + chunk]
                is_last = start + len(part) >= len(ids)
                core.prefill_chunk(seq, part, is_last=is_last)
        finally:
            seq.release()
    print(f"\n== torch.profiler：分块 {chunk} 单次 prefill 的 top kernels ==")
    averages = list(prof.key_averages())
    attrs = (("self_cuda_time_total", "self_device_time_total")
             if device.type == "cuda" else ("self_cpu_time_total", "cpu_time_total"))
    attr = next(
        (a for a in attrs if any(getattr(e, a, 0) for e in averages)),
        attrs[0],
    )
    for event in sorted(averages, key=lambda e: getattr(e, attr, 0), reverse=True)[:10]:
        print(f"  {str(event.key)[:58]:<58} {getattr(event, attr, 0) / 1000:10.3f} ms")


def _resolve_model(model_path: str | None) -> str:
    if model_path:
        return model_path
    from modelscope import snapshot_download

    print("正在加载 Qwen/Qwen3-0.6B，首次运行需要下载权重", flush=True)
    return snapshot_download("Qwen/Qwen3-0.6B", allow_patterns=[
        "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
        "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json",
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description="分块 prefill 耗时拆分诊断")
    ap.add_argument("--model", help="本地 HF 权重目录，省略则从魔搭下载 Qwen3-0.6B")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--length", type=int, default=2048, help="诊断用的长输入 token 数")
    ap.add_argument("--chunk", type=int, default=512, help="分块大小")
    ap.add_argument("--repeat", type=int, default=5, help="计时重复次数")
    ap.add_argument("--skip-kernels", action="store_true", help="跳过单层 kernel 微基准")
    ap.add_argument("--prefix-attn", default="padded", choices=["padded", "split"],
                    help="分块 prefill 的前缀 attention 实现")
    args = ap.parse_args()

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        print(f"GPU {torch.cuda.get_device_name()}  dtype={dtype}", flush=True)
    else:
        dtype = torch.float32
        print("WARNING: 未检测到 CUDA，CPU 结果仅供参考", flush=True)

    model_path = _resolve_model(args.model)
    torch.manual_seed(17)
    core = ModelCore(EngineConfig(
        model_path=model_path, device=str(device), dtype=dtype,
        num_pages=16, page_size=256, prefix_attention=args.prefix_attn,
    ))
    ids = torch.randint(
        0, core.model.cfg["vocab_size"], (args.length,),
        generator=torch.Generator().manual_seed(17),
    ).tolist()
    print(f"配置：length={args.length} chunk={args.chunk} repeat={args.repeat} "
          f"dtype={dtype} pages={core.num_total_pages} "
          f"prefix_attention={args.prefix_attn}", flush=True)

    with torch.inference_mode():
        full_ms, split_ms, per_chunk = _bench_e2e(core, ids, args.chunk, device, args.repeat)
        print("\n== 端到端 prefill（中位数，ms）==")
        print(f"  整段 {args.length}: {full_ms:.3f}")
        print(f"  分块 {args.chunk} 合计: {split_ms:.3f}")
        for i, value in enumerate(per_chunk, 1):
            print(f"    chunk {i}: {value:.3f}")
        if full_ms > 0:
            print(f"  分块/整段 = {split_ms / full_ms:.2f}x")

        all_ms, last_ms = _bench_lm_head(core, device, args.repeat)
        print("\n== norm + lm_head（2048 位置 vs 末位置）==")
        print(f"  全部 2048 位置: {all_ms:.3f} ms")
        print(f"  仅末位置:       {last_ms:.3f} ms")

        if not args.skip_kernels:
            print("\n== 单层 kernel 微基准（T=512, past=1536, total=2048）==")
            for name, value in _bench_kernels(core, device, args.repeat):
                print(f"  {name:<32} {value:8.3f} ms")

        _print_profile(core, ids, args.chunk, device)


if __name__ == "__main__":
    main()
