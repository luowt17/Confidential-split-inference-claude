#!/usr/bin/env bash
# 启动 cloud server (供 tmux 调用)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ai_infra
export HF_ENDPOINT=https://hf-mirror.com
cd /home/ChiCZ/repos/AI_Infra
CUDA_VISIBLE_DEVICES=1 python Q2_build/split_inference/cloud_server.py \
    --port 8001 --model Qwen/Qwen2.5-7B-Instruct --device cuda:0 2>&1 | tee /tmp/cloud_out.log
