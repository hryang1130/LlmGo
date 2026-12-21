#!/usr/bin/env bash
# M5 最终对比实验：baseline（M1 基线）vs optimized（新推理引擎）
# 产出 out/final_gpu_<时间戳>/ 与 out/final_gpu_<时间戳>_results.zip
# 用法（仓库根目录）：
#   bash run_final.sh                      # 默认从魔搭下载 Qwen3-0.6B
#   bash run_final.sh /path/to/Qwen3-0.6B  # 使用本地模型目录
set -euo pipefail
cd "$(dirname "$0")"

ARGS=()
if [ "${1:-}" != "" ]; then
  MODEL_PATH="$1"
  shift
  ARGS+=(--model "$MODEL_PATH")
fi

python -m experiment.M5.compare_engines --out out --rounds 3 "${ARGS[@]}" "$@" 2>&1 | tee /tmp/llmgo_final.log
