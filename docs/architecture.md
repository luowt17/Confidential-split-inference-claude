# 架构设计文档

## 系统总体架构

```mermaid
flowchart TD
    subgraph OnPrem["On-Prem (企业侧, GPU:0)"]
        A[Client / curl] --> B[FastAPI Server :8000]
        B --> C[embed_tokens]
        C --> D["hidden_states [seq, 3584]"]
        G --> H[norm + lm_head]
        H --> I[logits → sample]
        I -->|next token| C
        I -->|EOS / max_tokens| J[返回生成文本]
    end

    subgraph Cloud["Cloud (云端, GPU:1)"]
        E[FastAPI Server :8001] --> F["28 Decoder Layers
        (KV Cache 维护在此)"]
    end

    D -->|"HTTP POST /forward
    (hidden states 序列化)"| E
    F --> G["output hidden_states"]
    G -->|"HTTP Response
    (hidden states 序列化)"| B

    style OnPrem fill:#e8f5e9,stroke:#2e7d32
    style Cloud fill:#e3f2fd,stroke:#1565c0
```

## 数据流详解

### Prefill 阶段
```
1. [on-prem] tokenize(prompt) → input_ids [1, seq_len]
2. [on-prem] embed_tokens(input_ids) → hidden [1, seq_len, 3584]
3. [network] hidden → cloud (HTTP POST, ~29.4MB for 4K tokens)
4. [cloud]   28 layers forward → output_hidden [1, seq_len, 3584]
5. [network] output_hidden → on-prem (HTTP response)
6. [on-prem] norm + lm_head(output_hidden[:, -1:]) → logits → first_token
```

### Decode 阶段 (每步重复)
```
1. [on-prem] embed_tokens([next_token]) → hidden [1, 1, 3584]
2. [network] hidden → cloud (HTTP POST, ~7KB)
3. [cloud]   28 layers forward (用 KV cache) → output_hidden [1, 1, 3584]
4. [network] output_hidden → on-prem (HTTP response)
5. [on-prem] norm + lm_head → logits → sample → next_token
6. [on-prem] if EOS or max_tokens: stop
```

## 安全边界

```
┌─────────────────────────────────────────────────┐
│                  安全区域                         │
│  - 原始 prompt tokens                            │
│  - 生成的 output tokens                          │
│  - embedding 权重 (W_embed)                      │
│  - lm_head 权重                                  │
│  - Tokenizer                                     │
│                                    [on-prem]     │
└─────────────────────────────────────────────────┘
         ↕ hidden_states (中间层激活)
┌─────────────────────────────────────────────────┐
│                  非安全区域                       │
│  - 28 层 transformer 权重                        │
│  - KV cache                                      │
│  - 中间 hidden states                            │
│                                    [cloud]       │
└─────────────────────────────────────────────────┘
```

**风险评估**：
- 仅过 embedding 层的 hidden states ≈ 明文（可 100% 恢复 token）
- 过 4+ 层 transformer 后恢复率显著下降
- 建议：on-prem 多跑几层 transformer 再发送，或叠加 DP noise

## 优化后架构 (Q3)

```mermaid
sequenceDiagram
    participant C as Client
    participant O as On-Prem
    participant N as Network (500km/10Gbps)
    participant D as Cloud

    Note over O,D: 请求级流水线 — A/B 交错
    
    C->>O: Request A
    O->>O: embed(A)
    O->>N: hidden_A →
    N->>D: 
    C->>O: Request B
    O->>O: embed(B)
    D->>D: layers(A)  
    O->>N: hidden_B →
    N->>D: 
    D->>N: ← output_A
    D->>D: layers(B)
    N->>O: 
    O->>O: lm_head(A)
    O->>C: Response A
    D->>N: ← output_B
    N->>O: 
    O->>O: lm_head(B)
    O->>C: Response B
```

## 性能预测模型 (Q4)

```
TTFT = prefill_flops / (GPU_FLOPS × MFU) + 2 × (latency + data/BW)
TPOT = weight_bytes / (GPU_BW × MBU) + 2 × (latency + hidden_bytes/BW)
max_RPS = pipeline_factor / (TTFT + output_len × TPOT)
```

| 参数 | 含义 | 典型值 |
|------|------|--------|
| MFU | Prefill 计算效率 | 0.3-0.5 |
| MBU | Decode 显存带宽效率 | 0.5-0.7 |
| pipeline_factor | 流水线并发请求数 | 1-8 |
