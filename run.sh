#!/usr/bin/env bash
# 一键验证 split 前缀分块 attention：回归测试 + 4 组 diag + M3 split 调度对照
# 用法（仓库根目录）：
#   bash run.sh                      # 默认从魔搭下载 Qwen3-0.6B
#   bash run.sh /path/to/Qwen3-0.6B  # 使用本地模型目录，跳过下载
set -euo pipefail

cd "$(dirname "$0")"

MODEL_ARGS=()
if [ "${1:-}" != "" ]; then
  MODEL_ARGS=(--model "$1")
fi

echo "[1/4] 更新代码"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git pull --ff-only origin feat/infer-standalone || echo "[warn] git pull 失败，使用当前代码继续"
fi

echo "[2/4] 安装/确认依赖"
python -m pip install -q modelscope transformers safetensors

echo "[3/4] 运行回归测试"
python -m pytest engine/tests -q

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="m3_split_${STAMP}"
mkdir -p "$OUT_DIR"
echo "输出目录: $OUT_DIR"

echo "[4/4] 运行诊断与调度对照"
for attn in padded split; do
  for chunk in 512 128; do
    LOG="$OUT_DIR/diag_${attn}_chunk${chunk}.log"
    echo "--- diag prefix_attn=$attn chunk=$chunk ---"
    python -m experiment.M4.diag_chunk_prefill \
      --prefix-attn "$attn" --chunk "$chunk" --repeat 3 \
      ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} 2>&1 | tee "$LOG"
  done
done

echo "--- M3 bench_schedule prefix_attn=split ---"
python -m experiment.M3.bench_schedule \
  --prefix-attn split --out "$OUT_DIR" ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} 2>&1 | tee "$OUT_DIR/m3_split.log"

python - "$OUT_DIR" <<'PY'
import shutil
import sys

out = sys.argv[1]
archive = shutil.make_archive(out, "zip", out)
print(f"全部结果已打包: {archive}")
PY

echo "DONE · 请下载 ${OUT_DIR}.zip 发回"
