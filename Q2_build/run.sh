#!/usr/bin/env bash
# Q2 一键运行：启动拆分推理服务 → 测试 → GSM8K eval
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
CLOUD_PORT=8001
ONPREM_PORT=8000

echo "=========================================="
echo "Q2: Split Inference Build & Evaluation"
echo "=========================================="

# 清理旧进程
pkill -f "cloud_server.py" 2>/dev/null || true
pkill -f "onprem_server.py" 2>/dev/null || true
sleep 1

# 启动 Cloud Server (GPU:1)
echo "[1/4] 启动 Cloud Server (GPU:1, port ${CLOUD_PORT})..."
CUDA_VISIBLE_DEVICES=1 python split_inference/cloud_server.py \
    --port $CLOUD_PORT --model "$MODEL" --device cuda:0 &
CLOUD_PID=$!
echo "      PID=$CLOUD_PID"

# 等待 cloud 就绪
for i in $(seq 1 60); do
    if curl -s "http://127.0.0.1:${CLOUD_PORT}/health" > /dev/null 2>&1; then
        echo "      Cloud Server 就绪!"
        break
    fi
    sleep 2
done

# 启动 On-Prem Server (GPU:0)
echo "[2/4] 启动 On-Prem Server (GPU:0, port ${ONPREM_PORT})..."
CUDA_VISIBLE_DEVICES=0 python split_inference/onprem_server.py \
    --port $ONPREM_PORT --model "$MODEL" --device cuda:0 \
    --cloud-url "http://127.0.0.1:${CLOUD_PORT}" &
ONPREM_PID=$!
echo "      PID=$ONPREM_PID"

# 等待 on-prem 就绪
for i in $(seq 1 60); do
    if curl -s "http://127.0.0.1:${ONPREM_PORT}/health" > /dev/null 2>&1; then
        echo "      On-Prem Server 就绪!"
        break
    fi
    sleep 2
done

# 功能测试
echo ""
echo "[3/4] 功能测试: curl 生成文本..."
echo "  请求: 'What is 2+3?'"
RESP=$(curl -s -X POST "http://127.0.0.1:${ONPREM_PORT}/generate" \
    -H "Content-Type: application/json" \
    -d '{"prompt": "What is 2+3? Answer with just the number.", "max_tokens": 16, "temperature": 0.0}')
echo "  响应: $RESP"

echo ""
echo "  请求 (中文): '请用一句话介绍自己'"
RESP2=$(curl -s -X POST "http://127.0.0.1:${ONPREM_PORT}/generate" \
    -H "Content-Type: application/json" \
    -d '{"prompt": "请用一句话介绍自己", "max_tokens": 64, "temperature": 0.0}')
echo "  响应: $RESP2"

# GSM8K 评测
echo ""
echo "[4/4] GSM8K 评测..."
python eval_gsm8k.py --api-url "http://127.0.0.1:${ONPREM_PORT}" --num-samples 50

# 清理
echo ""
echo "清理进程..."
kill $CLOUD_PID $ONPREM_PID 2>/dev/null || true
wait $CLOUD_PID $ONPREM_PID 2>/dev/null || true

echo ""
echo "=========================================="
echo "Q2 完成!"
echo "=========================================="
