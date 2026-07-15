# Q4: Projection — 性能预测与校准

## 预测模型

基于 roofline 思想的解析模型，区分 prefill（compute-bound）和 decode（memory-bound）：

### Prefill (TTFT)
```
prefill_compute = flops_per_token × input_len / (GPU_FLOPS × MFU)
prefill_network = 2 × (latency + input_len × hidden × dtype / bandwidth)
TTFT = prefill_compute + prefill_network
```

### Decode (TPOT)
```
decode_compute = weight_bytes / (GPU_mem_bandwidth × MBU)   # 每 token 加载全部权重
decode_network = 2 × (latency + hidden × dtype / bandwidth)  # 单 token round-trip
TPOT = decode_compute + decode_network
```

### 最大请求率
```
e2e = TTFT + output_len × TPOT
max_rps = pipeline_factor / e2e
```

关键参数：
- **MFU** (Model FLOPs Utilization)：prefill 计算效率，典型 0.3-0.5
- **MBU** (Memory Bandwidth Utilization)：decode 显存带宽效率，典型 0.5-0.7
- **tp_size**：张量并行度，TP 聚合算力和显存带宽（32B+ 模型满足 TTFT SLO 必需）
- 二者通过 Q2/Q3 实测数据校准

## 实测校准结果 (Session 3)

用 Qwen2.5-7B on RTX3090 拆分推理实测（带网络模拟）校准：
- 实测 TTFT=104ms, TPOT=61ms → MFU=0.157, MBU=0.290
- 自洽验证：反预测得 TTFT=103.8ms/TPOT=61.01ms，与实测吻合

大模型外推（4K输入/3s TTFT/100ms TPOT SLO）：
| 场景 | TTFT | TPOT | Max RPS | SLO |
|------|------|------|---------|-----|
| Qwen3-32B, 单 H20 | 8151ms | 31.7ms | 0.06 | ✗ |
| Qwen3-32B, 8× H20 (TP=8) | 970ms | 8.35ms | 2.57 | ✓ |
| DeepSeek-V3, 8× H20 (TP=8) | 1037ms | 8.88ms | 2.42 | ✓ |

**关键发现**：单 GPU 无法满足 32B 的 TTFT SLO，必须张量并行 TP=8。

## 数据库

- `model_specs.json`：Qwen2.5-7B / Qwen3-32B / DeepSeek-V3 的架构参数
- `gpu_specs.json`：RTX3090 / H20 / H100 / A100 / 910B 的算力和带宽

## 校准方法（`calibrate.py`）

从实测 TTFT/TPOT 反推 MFU/MBU：
```
MFU = prefill_compute_flops / ((measured_TTFT - net_overhead) × GPU_FLOPS)
MBU = weight_bytes / ((measured_TPOT - net_overhead) × GPU_BW)
```
然后用校准后的 MFU/MBU 外推到大模型 + 大 GPU。

## 运行

```bash
bash run.sh
# 或用 Q2/Q3 实测数据校准:
MEASURED_TTFT=150 MEASURED_TPOT=35 bash run.sh
```

## 输出示例

- Qwen3-32B on H20 / 910B 的 TTFT / TPOT / max RPS 预测
- DeepSeek-V3 预测
- SLO 检查（4K 输入 / 3s TTFT / 100ms TPOT）

## 关键假设

1. Prefill compute-bound、decode memory-bound（大模型单请求场景成立）
2. Decode 每 token 需加载全部（激活）权重 —— MoE 模型用激活参数量
3. 网络延迟串行叠加在计算之上（未优化时）；`pipeline_factor` 表示流水线并发隐藏能力
4. DeepSeek-V3 用 MLA + MoE，此处用激活参数 ~37B 近似，KV cache 特性未精确建模
5. 未建模：连续批处理带来的吞吐提升、PagedAttention 显存效率（这些提升吞吐但不改变单请求延迟）
