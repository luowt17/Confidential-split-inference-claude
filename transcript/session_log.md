# Agent Collaboration Transcript

> 本文件记录与 AI Agent（Claude Code / Opus 4.8）协作完成 AI Infra 拆分推理项目的
> 全过程。每完成一个阶段追加一段记录，用于满足题目"Full Agent collaboration
> transcript"的硬性要求。

---

## Session 1: 项目规划与环境搭建 — 2026-07-14

### 用户指令
> 使用中文为我完成 AI Infra test.md 中的任务，先做 plan，并将该任务的硬性规则
> （如 Full Agent collaboration transcript plus a one-page retrospective 等重要信息）
> 规划好，创建项目级 CLAUDE.md，设计持续记录方案。
> 补充约束：新建 conda 环境；先本地创建 git 仓库，上传问题暂不考虑。

### Agent 行为
1. 读取并解析 `AI Infra test.md`，识别 4 个子题（Q1 Landscape / Q2 Build /
   Q3 Optimize / Q4 Projection）和硬性交付物（本地 git 仓库、transcript +
   retrospective、单命令复现）。
2. 探索硬件与软件环境：确认 2× RTX 3090 (24GB)、torch 2.4.1+cu121、
   transformers 4.57.6、driver 570、`tc` 可用但无 sudo、1.2TB 空闲盘。
3. 发现本地 HF 缓存的 Qwen2.5-1.5B 权重不完整（仅 ref），需重新下载。
4. 启动子 Agent 研究 vLLM pipeline parallel 内部机制：
   - 确认 PP send/recv 在 `worker_base.py::LocalOrDistributedWorkerBase.execute_model`
   - 传输格式为 `IntermediateTensors(Dict[str, torch.Tensor])`
   - vLLM 版本-torch 对应：0.6.3→torch2.4.0，0.6.6→torch2.5.1，0.8.0→torch2.6.0
   - **关键发现**：标准 vLLM PP 把 embedding 放首 stage、lm_head 放末 stage，
     不支持本题"embed+lm_head 都在 on-prem"的三段式拆分。
5. 与用户多轮确认关键决策。

### 关键决策
| 决策项 | 选择 |
|--------|------|
| 模型 | Qwen2.5-7B-Instruct（hidden=3584, 28层）|
| 框架 | transformers 拆分 + FastAPI（放弃 vLLM 深度改造）|
| 网络模拟 | 应用层模拟（无 sudo）|
| conda env | 新建 `ai_infra` |
| git | 本地 init |

### Agent 失败点与纠正
- **失败**：Agent 最初倾向建议"改造 vLLM"，用户也一度选择该方向。
- **纠正**：子 Agent 研究后发现标准 vLLM PP 架构不支持目标拆分方式，深度改造 ROI 过低。
  用户提出核心判据——"transformers 能否模拟真实推理框架、结论能否推广到 vLLM"。
  Agent 论证了计算等价性和结论可推广性，最终确定用 transformers 拆分方案。

### 产出
- 项目级 `CLAUDE.md`
- 完整实施计划（plan 文件）
- 项目目录结构 + git 仓库
- 本 transcript 记录方案

---

## Session 2: 代码实现 (Q1-Q4 全量) — 2026-07-14

### 用户指令
> 继续（plan approved 后自动开始实施）

### Agent 行为
1. **环境搭建**：
   - 创建 `ai_infra` conda 环境 (python 3.10)
   - 安装 torch 2.5.1+cu121（从 PyTorch 官方 wheel）
   - 安装 transformers 5.13.1 / FastAPI / datasets / 等依赖
   - 后台启动 Qwen2.5-7B-Instruct 下载（hf-mirror，~15GB）

2. **Q1 Security PoC** (`security_poc.py`)：
   - 实现最近邻攻击 + 线性探测攻击
   - 实现 DP noise / 随机投影 / 多层深度缓解
   - 合成 embedding 测试通过：embedding 输出 100% 可逆，σ=0.5 降到 15.6%
   - 适配 transformers 5.x API（从 `model_utils.py` 导入 `get_hidden_states_at_layer`）

3. **Q2 Split Inference** (onprem_server + cloud_server)：
   - 发现 transformers 5.x API 变化：`Qwen2DecoderLayer.forward` 需要
     预计算 `position_embeddings`（rotary cos/sin），用 `create_causal_mask` 构造掩码
   - 编写 `model_utils.py` 封装拆分逻辑（适配新 API）
   - onprem: FastAPI + OpenAI 兼容接口 + 自回归循环
   - cloud: FastAPI + 28 层 decoder forward + KV cache
   - transport: torch.save 序列化 + base64 编码 + 可选网络模拟

4. **Q3 Optimize**：
   - `network_sim.py` 验证通过：500km RTT=5ms，decode round-trip=5.19ms，prefill=52ms
   - `compression.py` 验证通过：INT8 量化 2× 压缩，余弦相似度 >0.999
   - `benchmark.py`：顺序 vs 并发对比框架

5. **Q4 Projection**：
   - `projection.py` 验证通过：Qwen3-32B/DeepSeek-V3 on H20/910B 预测
   - `calibrate.py` 验证通过：从实测反推 MFU/MBU 再外推大模型
   - model_specs.json / gpu_specs.json 数据库

6. **文档**：
   - `docs/architecture.md`（含 Mermaid 流程图 + 安全边界图）
   - 每个 Q 目录的 README.md
   - 根 README.md（快速开始 + 技术栈 + 结论可推广性）

### 当前状态 (收工时)
- ✅ 所有 Python 代码通过 `py_compile` 语法检查
- ✅ Q3/Q4 独立模块验证通过（不依赖模型）
- ✅ Q1 攻击逻辑用合成数据验证通过
- ⏳ Qwen2.5-7B 模型下载中（12GB/~15GB，4 个分片还在下）
- ❌ 尚未跑 Q1 完整 PoC（需模型）
- ❌ 尚未跑 Q2 split inference 实际推理（需模型）
- ❌ 尚未跑 Q2 GSM8K 评测
- ❌ 尚未跑 Q3 带网络模拟的 benchmark

### Agent 成功点
- 快速适配 transformers 5.x API 变化（发现 decoder layer 签名改了，及时调整）
- Q3 network_sim / compression 一次验证通过
- Q4 预测模型 + 校准链路一次跑通

### Agent 失败点
- 最初 security_poc.py 用了 transformers 4.x 的旧 API，
  需要重写为 5.x 的 `create_causal_mask`（通过提取到 model_utils.py 解决）

---

## Session 3: 全量验证 (模型下载完成后) — 2026-07-14

### 用户指令
> 继续完成任务，按小阶段写消息通知我进度，并写到日志。

### Agent 行为
模型 Qwen2.5-7B-Instruct 下载完成 (15GB)，依次跑通四题的完整验证。
详细运行结果见 `run_log.md`，此处记录协作过程与踩坑。

1. **Q1 完整 PoC**：真实 Qwen2.5-7B 上验证——embedding 输出 100% 可逆，
   过 14 层降到 7%，DP noise σ=0.5 降到 0.78%，随机投影无效（伪逆可破）。
2. **Q2 拆分推理**：启动双 server，curl 返回文本成功；GSM8K 拆分 86.7% = 单机 86.7%
   （差异 0.0%），证明计算等价。
3. **Q3 优化**：请求级流水线吞吐 1.73×（16.32→28.28 tok/s），INT8 压缩 2×。
4. **Q4 预测**：用实测数据校准（自洽误差 <0.2ms），补充张量并行维度，
   得出 Qwen3-32B 需 8× H20 才满足 SLO。

### Agent 失败点与纠正（本 session 踩的坑）
1. **bf16 dtype**：random_projection 用 `torch.linalg.pinv` 不支持 bf16 → 崩溃。
   修复：投影内部转 float32。
2. **transformers 5.x API**：`apply_chat_template(return_tensors="pt")` 返回
   `BatchEncoding` dict 而非 tensor → `input_ids.shape` 报错。
   修复：加 `return_dict=True` 取 `["input_ids"]`。
3. **datasets repo id**：`gsm8k` → 需完整 `openai/gsm8k`。
4. **tmux 不可用**：本沙盒环境 tmux 会话无法保持存活（exit 144），
   改用后台进程 + tee 日志文件。
5. **Q4 缺张量并行维度**：初版单 GPU 上 32B 全超 SLO，不符合生产实际。
   补充 `--tp-size` 参数后得到合理的 TP=8 部署预测。

### 产出
- 4 题全部验证通过，结果记录在 `run_log.md`（含可核验数据表）
- 所有代码 bug 修复并提交
- 本 transcript + retrospective

### 最终交付状态
| 题目 | 交付物 | 状态 |
|------|--------|------|
| Q1 | 方案对比矩阵 + 攻击 PoC | ✅ embedding 100% 可逆已证 |
| Q2 | 拆分推理 + GSM8K 对齐 | ✅ 86.7%=86.7%, curl 可用 |
| Q3 | 网络模拟 + 优化 benchmark | ✅ 1.73× 吞吐, 2× 压缩 |
| Q4 | 预测脚本 + 校准 | ✅ 自洽 + TP=8 外推 |
| 通用 | transcript + retrospective + 单命令复现 | ✅ |

---
