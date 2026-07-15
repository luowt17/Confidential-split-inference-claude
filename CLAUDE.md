# AI Infra — 拆分推理安全研究项目

## 项目目标
实现 LLM 拆分推理 PoC：embedding + lm_head 部署在企业侧(on-prem)，中间 transformer
layers 部署在云端(cloud)，hidden states 经网络传输。验证该方案的安全性、做性能优化
和大规模性能预测。

对应 4 个子题：
- Q1 Landscape：安全方案研究 + 隐层重建攻击 PoC
- Q2 Build：拆分推理实现 + GSM8K 精度对齐
- Q3 Optimize：计算-通信重叠优化 + 500km/10Gbps 链路模拟
- Q4 Projection：性能预测模型 + 大模型外推

## 环境
- conda env: `ai_infra` (python 3.10)
- GPU: 2× RTX 3090 (24GB), driver 570, CUDA 12.x
- 模型: Qwen2.5-7B-Instruct (`Qwen/Qwen2.5-7B-Instruct`)
- 框架: transformers + FastAPI（拆分推理）；可选 vLLM（baseline 对比）

## 技术选型依据（重要）
用 transformers 手动拆分模型而非改造 vLLM，原因：
1. 计算等价——transformers 与 vLLM 跑同一权重、同一前向，hidden states 数学上一致
2. 安全结论只取决于模型架构与层数，与框架无关，可直接迁移到 vLLM/SGLang
3. 性能公式通用；vLLM 的 PagedAttention/continuous batching 只影响吞吐与显存，
   不改变单请求延迟特征
4. 标准 vLLM PP 把 embedding 放首 stage、lm_head 放末 stage，不支持本题"embed+lm_head
   都在 on-prem"的拆分，深度改造 ROI 过低

## 运行
- `make setup` — 创建环境 + 下载模型
- `make q1` / `make q2` / `make q3` / `make q4` — 各题 PoC
- `make all` — 全部运行

## 代码约定
- 中文注释为主，函数 docstring 用英文
- Type hints 必须
- 每个 Q 目录有独立 README.md 和 run.sh
- 所有 PoC 单命令可复现

## Transcript 规范（硬性交付物）
每完成一个阶段，在 `transcript/session_log.md` 追加记录：
- 用户指令
- Agent 行为摘要
- 关键决策
- 失败与纠正

项目结束后在 `transcript/retrospective.md` 写一页回顾。

## tmux 约定
长时间运行（模型下载、GSM8K eval、benchmark）必须在 tmux session 中执行，
避免终端断开导致中断。
