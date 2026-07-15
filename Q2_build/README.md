# Q2: Build — 拆分推理实现

## 架构

将 Qwen2.5-7B 拆成两个独立进程，模拟企业-云通信：

```
on-prem (GPU:0, port 8000)                    cloud (GPU:1, port 8001)
┌──────────────────────────┐                  ┌──────────────────────────┐
│ FastAPI OpenAI-compat API│                  │ FastAPI internal API     │
│                          │                  │                          │
│ embed_tokens(input_ids)  │─── HTTP POST ──→│ 28 decoder layers        │
│        ↓ hidden_states   │    /forward      │ (KV cache 维护在此)      │
│                          │←── HTTP resp ───│ output hidden_states     │
│ norm + lm_head → logits  │                  │                          │
│ sample → next token      │                  └──────────────────────────┘
│ (autoregressive loop)    │
└──────────────────────────┘
         ↑ curl / OpenAI API
```

**安全性**：原始 token（输入 prompt 和输出 token）始终留在 on-prem，
云端只接收/返回中间 hidden states。

## 关键实现

### 模型拆分（`split_inference/model_utils.py`）
适配 transformers 5.x API：
- `compute_embeddings`：on-prem，token → embedding
- `run_decoder_layers`：cloud，执行 28 层 transformer（含 rotary embedding、causal mask、KV cache）
- `compute_logits`：on-prem，norm + lm_head → logits

> 注：transformers 5.x 的 `Qwen2DecoderLayer.forward` 需要预计算的
> `position_embeddings`（rotary cos/sin），并用 `create_causal_mask` 构造注意力掩码。

### 通信（`split_inference/transport.py`）
- `torch.save`/`torch.load` 序列化 tensor（保留 bf16 dtype），base64 编码走 HTTP
- 可选网络延迟模拟（供 Q3）

### 自回归循环（`split_inference/onprem_server.py`）
- Prefill：一次性发送 prompt 的所有 embedding
- Decode：每步发送 1 个 token 的 embedding，云端用 KV cache 增量计算
- KV cache 按 session_id 维护在云端，生成结束后清理

## 运行

```bash
bash run.sh
```

流程：启动 cloud server → 启动 on-prem server → curl 功能测试 → GSM8K 评测。

### 单独测试

```bash
# 启动服务
CUDA_VISIBLE_DEVICES=1 python split_inference/cloud_server.py --port 8001 --device cuda:0 &
CUDA_VISIBLE_DEVICES=0 python split_inference/onprem_server.py --port 8000 --device cuda:0 --cloud-url http://127.0.0.1:8001 &

# curl 测试
curl -X POST http://127.0.0.1:8000/generate \
    -H "Content-Type: application/json" \
    -d '{"prompt": "What is 2+3?", "max_tokens": 16, "temperature": 0.0}'
```

## GSM8K 评测

- `eval_baseline.py`：单机完整模型（贪心解码）
- `eval_gsm8k.py`：拆分推理 API（贪心解码）
- 两者准确率应一致（计算数学等价，贪心解码确定性）

```bash
# baseline
CUDA_VISIBLE_DEVICES=0 python eval_baseline.py --num-samples 50
# split (需先启动服务)
python eval_gsm8k.py --api-url http://127.0.0.1:8000 --num-samples 50
```

## 结论可推广性

本实现用 transformers 而非 vLLM，但结论可无损迁移到生产框架：
- 计算完全等价（同权重、同前向）
- 标准 vLLM PP 把 embedding/lm_head 放在首尾 stage，不支持本题"两者都在 on-prem"，
  深度改造 ROI 过低；transformers 手动拆分能精确控制拆分点，更适合 PoC 验证
