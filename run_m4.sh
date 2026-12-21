#!/usr/bin/env bash
# M4 多轮前缀缓存实验一键脚本（不拉代码、不装依赖）
# 用法（仓库根目录）：
#   bash run_m4.sh                      # 默认从魔搭下载 Qwen3-0.6B
#   bash run_m4.sh /path/to/Qwen3-0.6B  # 使用本地模型目录，跳过下载
set -euo pipefail

cd "$(dirname "$0")"

MODEL_ARGS=()
if [ "${1:-}" != "" ]; then
  MODEL_ARGS=(--model "$1")
fi

echo "[1/2] 运行回归测试"
python -m pytest engine/tests -q

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="m4_cache_${STAMP}"
mkdir -p "$OUT_DIR"
echo "输出目录: $OUT_DIR"

echo "[2/2] 运行 M4 前缀缓存实验（off/lru/fifo/cost）"
python -m experiment.M4.bench_prefix_cache \
  --out "$OUT_DIR" ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} 2>&1 | tee "$OUT_DIR/m4_cache.log"

python - "$OUT_DIR" <<'PY'
import shutil
import sys

out = sys.argv[1]
archive = shutil.make_archive(out, "zip", out)
print(f"全部结果已打包: {archive}")
PY

echo "DONE · 请下载 ${OUT_DIR}.zip 发回"
