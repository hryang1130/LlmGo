#!/usr/bin/env bash
# 启动 LlmGo 推理服务 + 内置 WebUI（默认使用实测最佳配置）
# 用法：
#   bash run_webui.sh                      # 默认模型 models/Qwen3-0.6B
#   bash run_webui.sh /path/to/Qwen3-0.6B  # 本地模型目录
# 可选环境变量：DEVICE=cuda DTYPE=bfloat16 PORT=8081 NUM_PAGES=256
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

echo "LlmGo WebUI: http://127.0.0.1:${PORT}/  model=${MODEL}"
echo "配置: schedule=${SCHEDULE:-fixed} chunk_cap=512 prefill_budget=512 prefix_cache=${PREFIX_CACHE:-lru}"

exec python -m engine.server \
  --model "$MODEL" --device "$DEVICE" --dtype "$DTYPE" \
  --num-pages "$NUM_PAGES" --page-size "$PAGE_SIZE" --max-batch-size "$MAX_BATCH_SIZE" \
  --schedule "${SCHEDULE:-fixed}" --step-cap 2048 --chunk-cap 512 --prefill-budget 512 \
  --prefix-cache "${PREFIX_CACHE:-lru}" --prefix-attention padded \
  --host "$HOST" --port "$PORT"
