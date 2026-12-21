#!/usr/bin/env bash
# 启动 LlmGo M1 基线版本（naive 连续批 + 无前缀缓存 + padded attention）
# 用法：
#   bash run_baseline.sh                      # 默认模型 models/Qwen3-0.6B
#   bash run_baseline.sh /path/to/Qwen3-0.6B
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL_PATH:-${1:-models/Qwen3-0.6B}}"
DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bfloat16}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8081}"
NUM_PAGES="${NUM_PAGES:-256}"
PAGE_SIZE="${PAGE_SIZE:-256}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"

echo "LlmGo BASELINE WebUI: http://127.0.0.1:${PORT}/  model=${MODEL}"
exec python -m engine.server \
  --model "$MODEL" --device "$DEVICE" --dtype "$DTYPE" \
  --num-pages "$NUM_PAGES" --page-size "$PAGE_SIZE" --max-batch-size "$MAX_BATCH_SIZE" \
  --profile baseline --host "$HOST" --port "$PORT"
