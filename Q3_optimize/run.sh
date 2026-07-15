#!/usr/bin/env bash
# Q3 一键运行：网络模拟 + 优化 benchmark
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
CLOUD_PORT=8011
ONPREM_PORT=8010

echo "=========================================="
echo "Q3: Optimize - 网络模拟 + 计算通信重叠"
echo "=========================================="

# 1. 展示网络模拟参数
echo ""
echo "[1/4] 网络模拟参数 (500km / 10Gbps):"
python network_sim.py

# 2. 展示压缩优化效果
echo ""
echo "[2/4] Hidden State 压缩优化:"
python compression.py

# 3. 启动带网络模拟的拆分推理服务
echo ""
echo "[3/4] 启动拆分推理服务 (启用网络模拟)..."
pkill -f "cloud_server.py" 2>/dev/null || true
pkill -f "onprem_server.py" 2>/dev/null || true
sleep 1

CUDA_VISIBLE_DEVICES=1 python ../Q2_build/split_inference/cloud_server.py \
    --port $CLOUD_PORT --model "$MODEL" --device cuda:0 --network-sim &
CLOUD_PID=$!

for i in $(seq 1 60); do
    curl -s "http://127.0.0.1:${CLOUD_PORT}/health" > /dev/null 2>&1 && break
    sleep 2
done

CUDA_VISIBLE_DEVICES=0 python ../Q2_build/split_inference/onprem_server.py \
    --port $ONPREM_PORT --model "$MODEL" --device cuda:0 \
    --cloud-url "http://127.0.0.1:${CLOUD_PORT}" --network-sim &
ONPREM_PID=$!

for i in $(seq 1 60); do
    curl -s "http://127.0.0.1:${ONPREM_PORT}/health" > /dev/null 2>&1 && break
    sleep 2
done

# 4. 运行 benchmark (顺序 vs 并发流水线)
echo ""
echo "[4/4] Benchmark: 优化前后对比..."
python benchmark.py --api-url "http://127.0.0.1:${ONPREM_PORT}" \
    --num-requests 8 --max-tokens 48 --concurrency 4

# 清理
kill $CLOUD_PID $ONPREM_PID 2>/dev/null || true
wait $CLOUD_PID $ONPREM_PID 2>/dev/null || true

echo ""
echo "Q3 完成!"
