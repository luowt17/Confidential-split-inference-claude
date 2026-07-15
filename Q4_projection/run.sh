#!/usr/bin/env bash
# Q4 一键运行：性能预测 + 校准 + 外推
set -euo pipefail
cd "$(dirname "$0")"

echo "=========================================="
echo "Q4: Projection - 性能预测与校准"
echo "=========================================="

# 1. 单 GPU 预测 (说明为何需要张量并行)
echo ""
echo "[1/4] Qwen3-32B on 单 H20 (SLO: 4K输入/3s TTFT, 100ms TPOT):"
python projection.py --model Qwen3-32B --gpu H20 \
    --input-len 4096 --output-len 256 --ttft-slo 3.0 --tpot-slo 0.1

# 2. 张量并行 (生产实际部署)
echo ""
echo "[2/4] Qwen3-32B on 8× H20 (TP=8, pipeline=8, 生产部署):"
python projection.py --model Qwen3-32B --gpu H20 \
    --input-len 4096 --output-len 256 --tp-size 8 --pipeline-factor 8 \
    --mfu 0.45 --mbu 0.6 --ttft-slo 3.0 --tpot-slo 0.1

# 3. DeepSeek-V3 预测
echo ""
echo "[3/4] DeepSeek-V3 on 8× H20 (TP=8):"
python projection.py --model DeepSeek-V3 --gpu H20 \
    --input-len 4096 --output-len 256 --tp-size 8 --pipeline-factor 8 \
    --mfu 0.45 --mbu 0.6 --ttft-slo 3.0 --tpot-slo 0.1

# 4. 用实测数据校准并外推
echo ""
echo "[4/4] 预测-实测校准 + 外推:"
echo "  (使用 Q2/Q3 实测数据)"
MEASURED_TTFT="${MEASURED_TTFT:-104}"
MEASURED_TPOT="${MEASURED_TPOT:-61}"
python calibrate.py \
    --measured-ttft-ms "$MEASURED_TTFT" \
    --measured-tpot-ms "$MEASURED_TPOT" \
    --input-len 42 --model Qwen2.5-7B --gpu RTX3090

echo ""
echo "Q4 完成!"
