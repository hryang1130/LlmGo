#!/usr/bin/env bash
# 启动 LlmGo 推理服务 + 内置 WebUI（默认 optimized profile，Qwen3-4B / 64 页 KV）
# 用法：
#   bash run_webui.sh                      # 默认模型 models/Qwen3-4B，首次自动下载
#   bash run_webui.sh /path/to/Qwen3-4B    # 本地模型目录
#   PROFILE=baseline bash run_webui.sh     # 切换到 baseline profile
# 可选环境变量：DEVICE=cuda DTYPE=bfloat16 PORT=8081 NUM_PAGES=64
set -euo pipefail
cd "$(dirname "$0")"

if [ -z "${MODEL_PATH:-}" ] && [ -z "${1:-}" ]; then
  MODEL="models/Qwen3-4B"
  AUTO_DOWNLOAD=1
else
  MODEL="${MODEL_PATH:-${1:-}}"
  AUTO_DOWNLOAD=0
fi

if [ ! -d "$MODEL" ]; then
  if [ "$AUTO_DOWNLOAD" = "1" ]; then
    echo "模型目录不存在，首次从魔搭下载 Qwen/Qwen3-4B 到 $MODEL ..."
    python - <<'DOWNLOAD'
from modelscope import snapshot_download
snapshot_download("Qwen/Qwen3-4B", local_dir="models/Qwen3-4B", allow_patterns=[
    "*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
    "vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json"])
DOWNLOAD
  else
    echo "模型目录不存在: $MODEL" >&2
    exit 1
  fi
fi

DEVICE="${DEVICE:-cuda}"
DTYPE="${DTYPE:-bfloat16}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8081}"
NUM_PAGES="${NUM_PAGES:-64}"
PAGE_SIZE="${PAGE_SIZE:-256}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
PROFILE="${PROFILE:-optimized}"

echo "LlmGo ${PROFILE^^} WebUI: http://127.0.0.1:${PORT}/  model=${MODEL}"
exec python -m engine.server \
  --model "$MODEL" --device "$DEVICE" --dtype "$DTYPE" \
  --num-pages "$NUM_PAGES" --page-size "$PAGE_SIZE" --max-batch-size "$MAX_BATCH_SIZE" \
  --profile "$PROFILE" --host "$HOST" --port "$PORT"
