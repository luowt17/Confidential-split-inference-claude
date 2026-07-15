#!/usr/bin/env bash
# 启动 cloud server (带网络模拟)
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ai_infra
export HF_ENDPOINT=https://hf-mirror.com
cd /home/ChiCZ/repos/AI_Infra
CUDA_VISIBLE_DEVICES=1 python Q2_build/split_inference/cloud_server.py \
    --port 8011 --model Qwen/Qwen2.5-7B-Instruct --device cuda:0 --network-sim 2>&1 | tee /tmp/cloud_netsim.log
