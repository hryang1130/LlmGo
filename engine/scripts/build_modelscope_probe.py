"""把当前引擎和实验入口拼成一个可直接上传的纯 Python 文件。"""
import ast
from pathlib import Path
import argparse

ENGINE = Path(__file__).resolve().parents[1]
MODULES = ("config.py", "cache.py", "layers.py", "models/qwen3.py",
           "core.py", "bench_interference.py")
HEADER = '''#!/usr/bin/env python3
"""LlmGo · 短请求 Decode 遇到长 Prefill 的单卡实验。

在魔搭 GPU 终端运行 python run.py，默认自动加载 Qwen/Qwen3-0.6B。
已有模型可运行 python run.py --model /path/to/Qwen3-0.6B。
离线自检用 python run.py --smoke-test，仅使用小型随机权重。
由 engine/scripts/build_modelscope_probe.py 生成。
"""
from __future__ import annotations
'''


def build():
    imports = {}
    sections = []
    for name in MODULES:
        lines = (ENGINE / name).read_text(encoding="utf8").splitlines()
        tree = ast.parse("\n".join(lines))
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                if isinstance(node, ast.Import) or (not node.level and node.module != "__future__"):
                    imports[ast.unparse(node)] = None
            elif not (node is tree.body[0] and ast.get_docstring(tree) is not None):
                continue
            lines[node.lineno-1:node.end_lineno] = [""] * (node.end_lineno-node.lineno+1)
        sections.append(f"# ---- engine/{name} ----\n\n" + "\n".join(lines).strip())
    code = HEADER + "\n" + "\n".join(imports) + "\n\n\n" + "\n\n\n".join(sections) + "\n"
    compile(code, "run.py", "exec")
    return code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ENGINE.parent/"out"/"modelscope"/"run.py")
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(build(), encoding="utf8", newline="\n")
    print(output.resolve())
