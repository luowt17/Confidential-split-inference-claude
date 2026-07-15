#!/usr/bin/env bash
# 一键环境搭建：创建 conda 环境 + 安装依赖 + 下载模型
# 用法: bash setup_env.sh
set -euo pipefail

ENV_NAME="ai_infra"
MODEL="Qwen/Qwen2.5-7B-Instruct"

echo "==> [1/3] 创建 conda 环境 ${ENV_NAME} (python 3.10)"
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^${ENV_NAME} "; then
    conda create -n "${ENV_NAME}" python=3.10 -y
fi
conda activate "${ENV_NAME}"

echo "==> [2/3] 安装依赖"
pip install -r requirements.txt

echo "==> [3/3] 下载模型 ${MODEL}"
# 使用 hf 镜像加速（如需）
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
python - <<'PY'
import os
from huggingface_hub import snapshot_download
model = "Qwen/Qwen2.5-7B-Instruct"
print(f"下载 {model} (endpoint={os.environ.get('HF_ENDPOINT')}) ...")
snapshot_download(repo_id=model, ignore_patterns=["*.gguf", "*.pth"])
print("模型下载完成")
PY

echo "==> 环境搭建完成。使用 'conda activate ${ENV_NAME}' 激活。"
