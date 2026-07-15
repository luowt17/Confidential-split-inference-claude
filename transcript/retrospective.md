# Retrospective: Agent Collaboration on AI Infra Split Inference

> 一页回顾：AI Agent（Claude Code / Opus 4.8）在本项目中哪里帮了忙、哪里犯了错、如何纠正。

## 项目概要
用 3 个 session 完成 LLM 拆分推理安全项目（Q1-Q4），核心验证：embedding+lm_head 在
企业侧、transformer 层在云端的拆分方案。真实 Qwen2.5-7B on 2× RTX 3090 跑通全部 PoC。

## Where Agent Helped（Agent 帮了什么）
- **架构研究提速**：并行启动子 Agent 研究 vLLM pipeline parallel 内部机制，快速定位
  `worker_base.py` 的 PP send/recv 逻辑，并发现"标准 PP 不支持 embed+lm_head 同侧"这一
  关键约束——避免了走 vLLM 深度改造的弯路。
- **代码脚手架**：一次性生成 4 题的 server/client/eval/benchmark/projection 代码骨架，
  结构清晰、含中文注释和 type hints。
- **快速适配 API 变化**：主动探测 transformers 5.x 的模型内部 API（decoder layer 签名、
  rotary embedding、causal mask），把拆分逻辑封装进 `model_utils.py`。
- **诚实的负面结论**：Q1 明确指出"随机投影降维无效（伪逆可破）"，Q4 记录"小 prompt
  校准 MFU 偏低"的局限，没有粉饰。
- **性能建模**：Q4 从第一性原理推导 prefill/decode 的 roofline 模型，并用实测数据校准，
  自洽验证误差 <0.2ms。

## Where Agent Failed（Agent 犯的错）
1. **框架选型判断偏差**：最初倾向"改造 vLLM"，但没有先评估标准 PP 的拆分限制，
   是子 Agent 研究后才发现不可行。
2. **API 版本假设错误**：多处代码基于 transformers 4.x 的旧 API 编写（`_prepare_4d_causal_
   attention_mask`、`apply_chat_template` 返回 tensor），在 5.x 上崩溃。
3. **dtype 疏忽**：random_projection 忘记 `torch.linalg.pinv` 不支持 bf16。
4. **环境假设**：默认 tmux 可用，实际本沙盒 tmux 无法保持存活。
5. **建模维度缺失**：Q4 初版无张量并行维度，导致单 GPU 上 32B 全超 SLO，脱离生产实际。

## How I Corrected It（如何纠正）
- **框架**：用户提出核心判据"transformers 结论能否推广到 vLLM"，Agent 论证计算等价性
  后确定用 transformers 拆分，并在 GSM8K 上用 0.0% 准确率差异实证了等价性。
- **API**：逐个跑 `py_compile` + 实际运行，报错后针对性修复（提取 model_utils、
  加 return_dict、转 float32、换 dataset id）。
- **环境**：tmux 失败后立即改用后台进程 + tee 日志，不纠缠。
- **建模**：补充 `--tp-size` 参数，重新给出符合生产的 TP=8 部署预测。

## Key Takeaways（3 个关键经验）
1. **先验证可行性再深入**：框架层面的深度改造前，先用子 Agent 摸清内部机制和约束，
   避免在错误方向上投入。本项目因此省下了改造 vLLM 的大量成本。
2. **依赖版本是头号踩坑源**：transformers 4.x→5.x 的 API 变化导致近半数运行时 bug。
   下次应在写代码前先探测目标库的实际 API 签名，而非依赖记忆中的旧 API。
3. **结论可推广性 > 工具真实性**：用轻量 transformers 而非重型 vLLM，只要论证了计算
   等价（GSM8K 0.0% 差异）和公式通用性，PoC 结论同样可信且更易验证。

## 下次优先改的 1 件事
**在编码前先用一个小脚本探测目标库的实际 API 签名**（`inspect.signature` + 试跑最小样例），
把版本适配成本从"运行时崩溃后修"提前到"编码前确认"，可消除本项目中约一半的 bug。
