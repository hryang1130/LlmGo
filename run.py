#!/usr/bin/env python3
"""LlmGo 单卡长输入干扰实验 · 唯一交付入口。

直接 `python run.py` 运行，默认从魔搭加载 Qwen3-0.6B。
实验逻辑在 experiment/M4/bench_interference.py，本文件只负责编排。
"""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import shutil
import traceback
from pathlib import Path

from experiment.M4.bench_interference import run_gpu, smoke_test, report


def main() -> None:
    ap = argparse.ArgumentParser(
        description="LlmGo 单卡长输入干扰实验，默认从魔搭加载 Qwen3-0.6B"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--model", help="使用本地 HF 权重目录，跳过下载")
    mode.add_argument("--smoke-test", action="store_true", help="CPU 随机小模型离线自检")
    ap.add_argument("--out", type=Path, help="保存结果的父目录，默认当前目录")
    ap.add_argument("--rounds", type=int, default=3, help="每个场景的测量次数，至少 3")
    args = ap.parse_args()

    if args.rounds < 3:
        ap.error("--rounds 至少为 3")
    if not __debug__:
        ap.error("请移除 -O 参数，保留页回收等断言")

    label = "cpu_smoke" if args.smoke_test else "gpu"
    path = (args.out or Path.cwd()) / f"llmgo_{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    path.mkdir(parents=True, exist_ok=False)
    print("输出目录", path.resolve(), flush=True)

    try:
        versions = {}
        for pkg in ("torch", "modelscope", "safetensors", "transformers"):
            try:
                versions[pkg] = importlib.metadata.version(pkg)
            except importlib.metadata.PackageNotFoundError:
                versions[pkg] = None
        versions.update(
            mode=label,
            model="random" if args.smoke_test else ("local" if args.model else "Qwen/Qwen3-0.6B"),
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        (path / "versions.json").write_text(json.dumps(versions, indent=2), encoding="utf8")

        if args.smoke_test:
            summary = smoke_test(path, args.rounds)
        else:
            summary = run_gpu(args.model, path, args.rounds)
        ok = report(path, summary, args.rounds)
    except (Exception, KeyboardInterrupt):
        (path / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        print("LLMGO_FAILED · 请查看诊断包中的 error.txt", flush=True)
        raise
    finally:
        archive = shutil.make_archive(str(path) + "_results", "zip", path)
        print("结果包", archive, flush=True)

    print("LLMGO_COMPLETE" if ok else "REVIEW_REQUIRED", label)


if __name__ == "__main__":
    main()
