#!/usr/bin/env bash
# Q1 一键运行：安全方案研究 PoC
set -euo pipefail
cd "$(dirname "$0")"

echo "=========================================="
echo "Q1: Security PoC - Hidden State Attack"
echo "=========================================="

python security_poc.py \
    --model Qwen/Qwen2.5-7B-Instruct \
    --num-samples 20 \
    --device cuda:0

echo ""
echo "Q1 PoC 运行完毕。详见 README.md 获取完整分析。"
