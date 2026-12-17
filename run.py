#!/usr/bin/env python3
"""LlmGo benchmark 入口。

直接 `python run.py` 运行，等价于 `python -m engine.bench_interference`。
实验代码在 engine/bench_interference.py，它会引用 engine 内的其他模块。
"""

from engine.bench_interference import main

if __name__ == "__main__":
    main()
