# AI Infra test case

### Requirements

You may use any Agent tools you like, but you must preserve your workflow with the Agent and submit that record to the Git repository together with your PoCs.

### Background

LLM inference is becoming increasingly popular, but enterprise customers have strict security requirements. For example, if a company sends a confidential document to a cloud-hosted LLM for reading or summarization, the model provider may be able to inspect the document, creating a risk of data leakage.

### Q1: Landscape

Based on the end-to-end workflow of LLM inference, research the available approaches for keeping data inside the enterprise environment while still preserving data security. For each approach, explain its impact on inference performance.

Also critically evaluate the AI Infra team's proposal below: is it actually safe to send hidden states to the cloud? Please validate your judgment with a runnable PoC, not just prose. For example, can the original input be reconstructed from the transmitted hidden states?

> **Proposed idea from the AI Infra team**
>
> Enterprise customers deploy a small amount of compute on-premises and rent a large amount of compute in the cloud, making the setup both economical and secure. The on-prem side runs the first and final layers of the model, such as embedding and unembedding. The hidden states produced by the first layer are sent over the network to the cloud. For example, if the prompt length is 8K and the hidden size is 5120, the transmitted tensor is `8192 * 5120 * dtype` in size. The cloud runs the middle layers, then sends the resulting hidden states back on-prem, where the final layer produces the output token. Prefill and decode both follow this flow, so the prompt, the first token, and all subsequent tokens remain invisible to the outside. Assume a single instance with 2 GPUs on-prem and 8 GPUs in the cloud.

### Q2: Build

Using the reference approach above, implement the solution with any Agent, using your own environment, such as a laptop, server, or GPU machine; an appropriate inference framework, such as vLLM, SGLang, or another framework you research yourself; and an open-source model. A small 1B-14B model is acceptable on a laptop.

You may need to modify the inference framework and deploy both the "on-prem" and "cloud" sides on a single machine, such as by running two framework instances, to simulate enterprise-to-cloud communication.

### Q3: Optimize

The solution above is fairly basic: while hidden states are in transit, compute is wasted. This happens, for example, when prefill hidden states are being sent back from the cloud to the enterprise side, and similarly during decode.

Assume the enterprise side is 500 km away from the cloud side, with 10 Gbps of public-network bandwidth. What methods would you use to improve cloud-side compute utilization and reduce compute cost? Think of **one or a few** possible solutions.

### Q4: Projection

Compare performance before and after applying your optimization method. Ideally, ground the analysis in a specific model and a specific GPU, and include both theoretical and quantitative analysis.

For a single instance, derive the maximum request rate for a specific model, such as Qwen3-32B or DeepSeek-V3/V4, on a specific accelerator, such as H20 or 910B, under a specific SLO, such as 4K input within 3 seconds and TPOT of 100 ms.

---

## Deliverables

Each question must include a runnable and reproducible PoC, not just a written explanation.

| Question | Deliverable (PoC focused) |
| --- | --- |
| Q1: Landscape | 1. Research on confidentiality-preserving approaches and their impact on inference performance. A table or matrix is recommended. 2. **Security PoC:** a runnable script that attempts to reconstruct the original input from the transmitted hidden states, quantifies the recovery rate, and then demonstrates mitigations that lower that recovery rate. |
| Q2: Build | 1. A runnable split-inference implementation: repository plus a one-command startup flow, where `curl` returns generated text. 2. A GSM8K run where accuracy matches the monolithic model baseline, with the comparison included. |
| Q3: Optimize | 1. An implementation of your optimization methods (one or a few). 2. **Reproducible before-and-after measurements** over a simulated 500 km / 10 Gbps link, covering cloud-side utilization, throughput, and cost, with reproduction scripts and raw data. |
| Q4: Projection | 1. **A runnable projection script:** input model / GPU / SLO, output predicted TTFT / TPOT / maximum request rate. 2. **Predict-vs-measure calibration:** validate the model using the small-scale measurements from Q2 / Q3, then extrapolate to the target large model, such as Qwen3-32B or DS-V3/V4 on the specified GPU, and state your assumptions clearly. |

### General Requirements

- GitHub repository: code plus design document / README plus architecture diagram.
- Full Agent collaboration transcript plus a one-page retrospective: where the Agent helped, where it failed, and how you corrected it.
- All PoCs must be reproducible with a single command, whether via scripts, images, or any equivalent approach.

Framework, model, and hardware are all up to you. A laptop plus a small model, 1B-14B and CPU acceptable, is enough to prove the mechanism. If your conclusion depends on a public-network link, explain how you simulated 500 km / 10 Gbps.
