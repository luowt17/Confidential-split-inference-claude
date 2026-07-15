# Q1: Landscape — 安全方案对比与 Hidden States 安全性验证

## 数据安全推理方案对比矩阵

| 方案 | 原理 | 推理性能影响 | 安全等级 | 实际可用性 | 典型代表 |
|------|------|-------------|----------|-----------|---------|
| **全同态加密 (FHE)** | 在密文域直接计算 | 1000-10000× 慢 | ★★★★★ | 仅小模型可行 | Concrete ML, HElib |
| **可信执行环境 (TEE)** | Intel SGX / NVIDIA CC | 5-15% overhead | ★★★★☆ | 仅 H100 有 GPU CC | NVIDIA Confidential Computing |
| **安全多方计算 (MPC)** | 秘密分享 + 交互协议 | 10-100× 慢 | ★★★★☆ | 通信量大，延迟高 | CrypTen, MP-SPDZ |
| **差分隐私 (DP)** | 向激活/梯度加噪 | 精度损失 2-10% | ★★★☆☆ | 更适合训练 | Opacus |
| **拆分推理 (Split Inference)** | 首尾层 on-prem，中间层 cloud | 增加 RTT 延迟 | ★★⚠️ 需验证 | ← 本题方案 |
| **知识蒸馏 on-prem** | 小模型完全本地运行 | 精度损失大 | ★★★★★ | 牺牲模型质量 | DistilBERT 系列 |
| **推理卸载 (Offloading)** | 完全本地但分阶段加载 | I/O 瓶颈 | ★★★★★ | 不涉及数据外传 | DeepSpeed ZeRO-Inference |

## 拆分推理方案安全性评估

### 核心风险：Embedding 层输出是可逆的

**发现**：LLM 的 embedding 层是一个简单的查表操作：
```
hidden_state = W_embed[token_id]   # W: [vocab_size, hidden_dim]
```

攻击者截获 hidden state 后，通过最近邻搜索即可 100% 还原 token id：
```
recovered_token = argmin_v ||W_embed[v] - hidden_state||
```

→ **如果只在 on-prem 跑 embedding 层，等同于明文传输！**

### 安全性随层数增加而提升

过更多 transformer 层后，hidden state 经历：
1. Multi-head attention（non-linear, cross-token mixing）
2. Feed-forward network（non-linear activation）
3. Layer normalization（信息压缩）

每层都增加了重建难度。实验显示：
- Layer 0 (embedding only): ~100% 可恢复
- Layer 1-2: 恢复率开始下降
- Layer 4+: 恢复率显著降低
- Layer 8+: 恢复率很低

### 建议的安全拆分方案

```
安全性递增 →
┌────────┬──────────────────────────────┬────────────┐
│on-prem │         cloud                │  on-prem   │
│embed+  │    transformer layers        │  last few  │
│前N层   │    (N+1 ~ M)                 │  +lm_head  │
└────────┴──────────────────────────────┴────────────┘
N越大 → 越安全 → on-prem 计算越重 → 性能 tradeoff
```

## 运行 PoC

```bash
bash run.sh
# 或直接:
python security_poc.py --model Qwen/Qwen2.5-7B-Instruct --num-samples 20
```

## 输出
- 各层 hidden state 的 token 恢复率
- DP noise 缓解效果曲线
- 随机投影缓解效果
- 安全性结论与建议
