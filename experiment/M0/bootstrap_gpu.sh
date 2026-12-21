#!/usr/bin/env bash
# LlmGo engine M0 一键环境脚本（AutoDL 4090 / Ubuntu 22.04）
# 用法: bash experiment/M0/bootstrap_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

PY=python3.12
if ! command -v $PY >/dev/null 2>&1; then PY=python3; fi

$PY -m venv .venv-engine
source .venv-engine/bin/activate
pip install -U pip

# PyTorch 2.8.0 + CUDA 12.8（4090 sm89）
pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0+cu128'
pip install transformers safetensors pytest
# flash-attn 官方预编译 wheel（M2 融合对照用，M0 不依赖）
pip install 'flash-attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl' || echo "flash-attn 安装失败可忽略，M0 不需要"

python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'

# 模型（AutoDL 国内区走 hf-mirror 更快）
export HF_ENDPOINT=https://hf-mirror.com
pip install -U 'huggingface_hub[cli]'
hf download Qwen/Qwen3-0.6B --local-dir models/Qwen3-0.6B
# 需要 1.7B 容量实验时再下：
# hf download Qwen/Qwen3-1.7B --local-dir models/Qwen3-1.7B

# M0 验收
python -m pytest engine/tests -q
python -m experiment.M0.align_hf --model models/Qwen3-0.6B --tokens 32
echo "M0 完成：对齐报告在 out/experiments/"
