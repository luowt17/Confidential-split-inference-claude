#!/usr/bin/env bash
# 启动 on-prem server (供 tmux 调用)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ai_infra
export HF_ENDPOINT=https://hf-mirror.com
cd /home/ChiCZ/repos/AI_Infra
CUDA_VISIBLE_DEVICES=0 python Q2_build/split_inference/onprem_server.py \
    --port 8000 --model Qwen/Qwen2.5-7B-Instruct --device cuda:0 \
    --cloud-url http://127.0.0.1:8001 2>&1 | tee /tmp/onprem_out.log
