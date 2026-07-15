# AI Infra — LLM 拆分推理安全研究

## 项目概述

本项目实现一个 LLM 拆分推理方案的完整 PoC：
- **企业侧 (on-prem)**：运行 embedding 层和 lm_head 层，处理 token↔hidden state 转换
- **云端 (cloud)**：运行 28 层 transformer decoder blocks，处理核心计算

通过将 token 级别的输入/输出限制在企业侧，确保原始文本不暴露给云端。

## 验证结果速览 (真实 Qwen2.5-7B on 2× RTX 3090)

| 题目 | 关键结果 |
|------|----------|
| **Q1 安全性** | Embedding 输出 **100% 可逆**（明文级风险）；过 14 层降到 7%；DP noise σ=0.5 降到 0.78%；随机投影无效 |
| **Q2 拆分推理** | curl 返回正确文本；GSM8K **拆分 86.7% = 单机 86.7%（差异 0.0%）**，证明计算等价 |
| **Q3 优化** | 请求级流水线吞吐 **1.73×**（16.32→28.28 tok/s）；INT8 压缩 **2×**（余弦相似度 0.99997）|
| **Q4 预测** | 校准自洽（误差<0.2ms）；Qwen3-32B 需 **8× H20 (TP=8)** 才满足 SLO（TTFT 970ms, 2.57 req/s）|

详见 [`transcript/run_log.md`](transcript/run_log.md) 获取完整可核验数据。

```mermaid
graph LR
    A[Client / curl] -->|OpenAI API| B[On-Prem Server<br>GPU:0, port 8000]
    B -->|embed_tokens| C{Hidden States<br>shape: seq×3584}
    C -->|HTTP POST<br>/forward| D[Cloud Server<br>GPU:1, port 8001]
    D -->|28 decoder layers| E{Output Hidden States}
    E -->|HTTP Response| B
    B -->|norm + lm_head<br>→ logits → sample| F[Generated Token]
    F -->|autoregressive loop| B
```

## 快速开始

```bash
# 1. 环境搭建
bash setup_env.sh

# 2. 运行单个题目
make q1  # 安全方案研究 + 攻击 PoC
make q2  # 拆分推理实现 + GSM8K 评测
make q3  # 网络模拟 + 优化 + benchmark
make q4  # 性能预测 + 校准

# 3. 运行所有
make all
```

## 技术栈

| 组件 | 技术选择 | 原因 |
|------|----------|------|
| 模型 | Qwen2.5-7B-Instruct | 28层, hidden=3584, bf16~15GB 可单卡装载 |
| 推理框架 | transformers + 自定义拆分 | 计算等价于 vLLM，可推广，完全可控 |
| 服务化 | FastAPI + uvicorn | 轻量、支持 async |
| 通信 | HTTP + msgpack 序列化 | 可插入延迟/压缩/测量 |
| 网络模拟 | 应用层延迟注入 | 无需 sudo，完全可复现 |
| GPU | 2× RTX 3090 (24GB) | on-prem=GPU:0, cloud=GPU:1 |

## 结论可推广性

本 PoC 使用 transformers 库实现拆分推理，其结论可无损迁移到 vLLM/SGLang 等生产推理框架：

1. **计算等价**：transformers 与 vLLM 执行相同的模型权重和前向计算
2. **安全性与框架无关**：隐层重建攻击只取决于模型架构和层数
3. **性能模型通用**：延迟/吞吐/利用率的公式适用于任何框架

## 项目结构

```
AI_Infra/
├── Q1_landscape/     # 安全方案研究 + 攻击 PoC
├── Q2_build/         # 拆分推理实现 + GSM8K 评测
├── Q3_optimize/      # 网络模拟 + 优化 + benchmark
├── Q4_projection/    # 性能预测 + 校准 + 外推
├── transcript/       # Agent 协作记录 + 回顾
├── CLAUDE.md         # 项目级 Agent 指令
├── setup_env.sh      # 一键环境搭建
├── Makefile          # 运行入口
└── requirements.txt  # 依赖
```

## 硬件环境

- 2× NVIDIA RTX 3090 (24GB VRAM each)
- 20 CPU cores, 219GB RAM
- NVIDIA driver 570, CUDA 12.x
- 1.2TB 可用磁盘

## 网络模拟参数

模拟 500km / 10Gbps 公网链路：
- 单向延迟：2.5ms（光纤 200km/ms → 500km ≈ 2.5ms）
- RTT：5ms
- 带宽：10 Gbps = 1.25 GB/s
- Prefill 4K tokens 传输量：4096 × 3584 × 2 bytes (bf16) = 29.4 MB → 传输 ~23.5ms
- Decode 单 token 传输量：3584 × 2 bytes = 7 KB → 传输 ~0.006ms（可忽略，延迟主导）
