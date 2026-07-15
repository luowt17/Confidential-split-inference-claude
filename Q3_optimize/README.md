# Q3: Optimize — 计算通信重叠优化

## 问题分析

拆分推理的核心瓶颈：**每个 token 生成需要一次 on-prem → cloud → on-prem 网络往返**。

在 500km / 10Gbps 链路下：
- 单向延迟：2.5ms（光纤传播 500km / 200km·ms⁻¹）
- RTT：5ms
- Decode 单 token round-trip：**5.19ms**（延迟主导，数据仅 7KB）
- Prefill 4K round-trip：**52ms**（带宽主导，数据 29.4MB×2）

而 decode 单 token 的计算时间在 RTX 3090 上约 27ms（memory-bound）。
**网络 RTT (5ms) 占 TPOT 的 ~16%，且这段时间云端 GPU 完全空闲**。

## 优化方案

### 方案 1：请求级流水线（Pipeline Batching）
多个请求交错调度：当请求 A 的 hidden states 在网络传输时，云端 GPU 处理请求 B 的计算。
- 实现：`benchmark.py` 用 asyncio 并发发送多请求
- 效果：并发度 N 时，网络延迟被 N 个请求的计算填充，GPU 利用率提升

### 方案 2：Hidden State 压缩（`compression.py`）
INT8 per-token 量化：
- 传输量：bf16 29.4MB → int8 14.7MB（压缩 2×）
- 余弦相似度 >0.999，对模型输出影响极小
- Prefill 传输时间：23.5ms → 11.8ms（节省 11.7ms）

### 方案 3：Speculative 拆分（理论分析，见 README）
on-prem 侧小 draft model 投机生成，批量验证减少 round-trip 次数。

## 网络模拟方法（无 sudo）

由于环境无 sudo 权限，使用**应用层模拟**代替 `tc netem`：
- `network_sim.py`：通过 `time.sleep(latency + bytes/bandwidth)` 注入延迟和带宽约束
- 集成在 `transport.py` 的 `NetworkConfig.simulate_transfer()` 中
- 服务启动时加 `--network-sim` 启用

**与 tc netem 的等价性**：应用层模拟在传输的两端注入相同的延迟/带宽约束，
对端到端延迟的影响与内核级 netem 一致（差异仅在于不模拟 TCP 拥塞控制等细节，
但对本场景的 hidden state 传输量而言可忽略）。

## 运行

```bash
bash run.sh
```

输出：网络参数、压缩效果、顺序 vs 并发 benchmark 对比。

## 测量指标
- TTFT / TPOT
- Throughput (tokens/s)
- Cloud GPU 利用率估算
- 网络开销占比
