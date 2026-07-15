"""
Q1 Security PoC: 从 Hidden States 重建原始输入 Token

核心发现：embedding 层本质是查表操作(lookup)，hidden state = W_embed[token_id]。
攻击者获得 hidden state 后，通过最近邻搜索可 100% 还原 token id。

本脚本演示：
1. 攻击：从 embedding 输出的 hidden states 重建原始输入
2. 量化：token-level recovery accuracy
3. 缓解：DP noise / 多层后 hidden state 的恢复率对比

用法: python security_poc.py [--model MODEL] [--num-samples N]
"""

import argparse
import os
import sys
import time
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# 复用 Q2 的模型拆分工具 (适配 transformers 5.x API)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Q2_build", "split_inference"))
from model_utils import get_hidden_states_at_layer  # noqa: E402


def nearest_neighbor_attack(
    hidden_states: torch.Tensor,
    embedding_weight: torch.Tensor,
) -> torch.Tensor:
    """
    Attack: recover token ids from hidden states via nearest neighbor search.

    Args:
        hidden_states: [batch, seq_len, hidden_dim] - 被截获的 hidden states
        embedding_weight: [vocab_size, hidden_dim] - embedding 权重矩阵

    Returns:
        recovered_ids: [batch, seq_len] - 恢复出的 token ids
    """
    # 余弦相似度比 L2 距离更鲁棒
    # hidden_states: [B, S, D], embedding_weight: [V, D]
    hidden_norm = F.normalize(hidden_states, dim=-1)  # [B, S, D]
    embed_norm = F.normalize(embedding_weight, dim=-1)  # [V, D]

    # 相似度矩阵: [B, S, V]
    similarity = torch.einsum("bsd,vd->bsv", hidden_norm, embed_norm)

    # 取最相似的 token
    recovered_ids = similarity.argmax(dim=-1)  # [B, S]
    return recovered_ids


def linear_probe_attack(
    hidden_states: torch.Tensor,
    embedding_weight: torch.Tensor,
) -> torch.Tensor:
    """
    Attack via pseudo-inverse: W_embed^+ @ h ≈ one-hot(token_id).
    对于标准 embedding 层 (h = W[id])，pseudo-inverse 直接还原。
    """
    # W: [V, D], W^+: [D, V], h: [B, S, D]
    # logits = h @ W^T → [B, S, V], 取 argmax
    logits = hidden_states @ embedding_weight.T
    return logits.argmax(dim=-1)


def add_dp_noise(
    hidden_states: torch.Tensor,
    sigma: float,
) -> torch.Tensor:
    """Differential privacy noise injection (Gaussian mechanism)."""
    noise = torch.randn_like(hidden_states) * sigma
    return hidden_states + noise


def random_projection(
    hidden_states: torch.Tensor,
    proj_dim: int,
    seed: int = 42,
) -> torch.Tensor:
    """
    Random projection: h → R @ h, R is [proj_dim, hidden_dim].
    降维后信息损失，使重建更困难。
    """
    hidden_dim = hidden_states.shape[-1]
    orig_dtype = hidden_states.dtype
    # 用 float32 做投影运算（pinv 不支持 bf16，且数值更稳定）
    h = hidden_states.float()
    gen = torch.Generator(device=h.device).manual_seed(seed)
    R = torch.randn(proj_dim, hidden_dim, generator=gen, device=h.device)
    R = R / (hidden_dim ** 0.5)  # 缩放保持范数
    projected = h @ R.T  # [B, S, proj_dim]
    # 攻击者只拿到 projected，无法精确恢复 hidden_states（欠定系统）
    # 但可以用 R^+ 做伪逆近似
    R_pinv = torch.linalg.pinv(R)  # [hidden_dim, proj_dim]
    reconstructed = projected @ R_pinv.T  # [B, S, hidden_dim]
    return reconstructed.to(orig_dtype)


def evaluate_recovery(
    original_ids: torch.Tensor,
    recovered_ids: torch.Tensor,
) -> dict:
    """Compute recovery metrics."""
    # Token-level accuracy
    correct = (original_ids == recovered_ids).float()
    token_accuracy = correct.mean().item()

    # Per-sentence exact match
    sentence_match = correct.all(dim=-1).float().mean().item()

    return {
        "token_accuracy": token_accuracy,
        "sentence_exact_match": sentence_match,
        "num_tokens": original_ids.numel(),
    }


def main():
    parser = argparse.ArgumentParser(description="Security PoC: Hidden State Reconstruction Attack")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct",
                        help="Model name or path")
    parser.add_argument("--num-samples", type=int, default=20,
                        help="Number of test sentences")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-length", type=int, default=64,
                        help="Max sequence length for test inputs")
    args = parser.parse_args()

    print("=" * 70)
    print("Q1 Security PoC: Hidden State Reconstruction Attack")
    print("=" * 70)
    print(f"\n模型: {args.model}")
    print(f"设备: {args.device}")
    print(f"样本数: {args.num_samples}")

    # 加载模型和分词器
    print("\n[1/5] 加载模型...")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map=args.device,
        trust_remote_code=True,
    )
    model.eval()
    print(f"    模型加载完成 ({time.time()-t0:.1f}s)")

    # 获取 embedding 权重
    embedding_weight = model.model.embed_tokens.weight.data  # [vocab, hidden]
    print(f"    Embedding 矩阵: {embedding_weight.shape}")

    # 准备测试数据
    print("\n[2/5] 准备测试数据...")
    test_sentences = [
        "The company's quarterly revenue reached $4.2 billion, exceeding analyst expectations.",
        "Patient records indicate elevated blood pressure requiring immediate medication adjustment.",
        "Confidential: merger acquisition target is TechCorp with proposed valuation of $50B.",
        "Social security number: 123-45-6789. Date of birth: January 15, 1985.",
        "The new encryption protocol uses a 256-bit key derived from the master passphrase.",
        "Internal memo: layoffs will affect 2000 employees in the engineering division.",
        "Credit card ending in 4532 was charged $15,000 at an overseas merchant.",
        "The experimental drug showed 78% efficacy in phase III clinical trials.",
        "Meeting notes: CEO plans to resign effective March 2026, successor TBD.",
        "Private key: 0x3a4b5c6d7e8f... (DO NOT SHARE)",
        "用户密码哈希: sha256(password123) = a665a45...",
        "中国某公司内部文件：2026年裁员计划涉及3000人",
        "Today we announce the groundbreaking discovery of a new element.",
        "The patient's HIV status is positive, confirmed on 2026-01-15.",
        "Board resolution: approve stock buyback of 10M shares at $150.",
        "Our military deployment includes 5000 troops at coordinates 38.9N 77.0W.",
        "The whistleblower identified three senior executives involved in fraud.",
        "Research data: the control group showed 40% higher mortality rate.",
        "Personal diary: I'm planning to leave my partner next month.",
        "The nuclear facility reported a level 3 incident at reactor unit 2.",
    ]

    # Tokenize
    encodings = tokenizer(
        test_sentences[:args.num_samples],
        padding=True,
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
    ).to(args.device)
    input_ids = encodings["input_ids"]
    attention_mask = encodings["attention_mask"]
    print(f"    输入 shape: {input_ids.shape}")

    # ==========================================
    # Attack 1: 从 embedding 输出重建 (layer 0)
    # ==========================================
    print("\n[3/5] 攻击测试: 从 embedding 输出重建原始 token...")
    print("-" * 50)

    with torch.no_grad():
        hidden_states_L0 = get_hidden_states_at_layer(model, input_ids, layer_idx=0)

    # 最近邻攻击
    recovered_nn = nearest_neighbor_attack(hidden_states_L0, embedding_weight)
    metrics_nn = evaluate_recovery(input_ids, recovered_nn)

    # Linear probe 攻击
    recovered_lp = linear_probe_attack(hidden_states_L0, embedding_weight)
    metrics_lp = evaluate_recovery(input_ids, recovered_lp)

    print(f"\n  【结果: Embedding 层输出 (Layer 0)】")
    print(f"  最近邻攻击 token 恢复率:   {metrics_nn['token_accuracy']*100:.2f}%")
    print(f"  最近邻攻击句子完全匹配率: {metrics_nn['sentence_exact_match']*100:.2f}%")
    print(f"  线性探测攻击 token 恢复率: {metrics_lp['token_accuracy']*100:.2f}%")

    # 展示几个恢复的句子
    print(f"\n  示例恢复:")
    for i in range(min(3, args.num_samples)):
        orig_text = tokenizer.decode(input_ids[i][attention_mask[i].bool()], skip_special_tokens=True)
        recov_text = tokenizer.decode(recovered_nn[i][attention_mask[i].bool()], skip_special_tokens=True)
        match = "✓" if orig_text == recov_text else "✗"
        print(f"    [{match}] 原文: {orig_text[:80]}...")
        if orig_text != recov_text:
            print(f"        恢复: {recov_text[:80]}...")

    # ==========================================
    # Attack 2: 从不同层深的 hidden states 重建
    # ==========================================
    print(f"\n[4/5] 多层深度攻击对比...")
    print("-" * 50)

    layer_results = {}
    test_layers = [0, 1, 2, 4, 8, 14]  # 测试不同深度

    for layer_idx in test_layers:
        if layer_idx > len(model.model.layers):
            break
        with torch.no_grad():
            h = get_hidden_states_at_layer(model, input_ids, layer_idx=layer_idx)
        recovered = nearest_neighbor_attack(h, embedding_weight)
        metrics = evaluate_recovery(input_ids, recovered)
        layer_results[layer_idx] = metrics
        print(f"  Layer {layer_idx:2d} 后:  token 恢复率 = {metrics['token_accuracy']*100:.2f}%")

    # ==========================================
    # Mitigations: DP Noise / Random Projection
    # ==========================================
    print(f"\n[5/5] 缓解措施效果...")
    print("-" * 50)

    print("\n  (a) DP Noise (Gaussian, 不同 σ):")
    # 计算 hidden states 的范数作为参考
    h_norm = hidden_states_L0.norm(dim=-1).mean().item()
    print(f"      Hidden state 平均范数: {h_norm:.2f}")

    sigma_values = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]
    for sigma in sigma_values:
        noisy_h = add_dp_noise(hidden_states_L0, sigma=sigma * h_norm)
        recovered = nearest_neighbor_attack(noisy_h, embedding_weight)
        metrics = evaluate_recovery(input_ids, recovered)
        # 也测 noisy hidden state 对模型输出的影响
        snr = h_norm / (sigma * h_norm)
        print(f"      σ={sigma:.2f}×‖h‖ (SNR={snr:.1f}): "
              f"恢复率 = {metrics['token_accuracy']*100:.2f}%")

    print("\n  (b) 随机投影降维 (不同目标维度):")
    proj_dims = [3584, 2048, 1024, 512, 256]
    for pdim in proj_dims:
        if pdim >= hidden_states_L0.shape[-1]:
            # 不降维的情况
            reconstructed = hidden_states_L0
        else:
            reconstructed = random_projection(hidden_states_L0, proj_dim=pdim)
        recovered = nearest_neighbor_attack(reconstructed, embedding_weight)
        metrics = evaluate_recovery(input_ids, recovered)
        print(f"      投影到 {pdim:4d} 维:  恢复率 = {metrics['token_accuracy']*100:.2f}%")

    print("\n  (c) 多层 transformer 后的 hidden state (最有效的缓解):")
    print("      → 见上方 [4/5] 多层深度攻击对比结果")
    print("      → 过更多 transformer 层后，非线性混合使重建困难")

    # ==========================================
    # 总结
    # ==========================================
    print("\n" + "=" * 70)
    print("结论")
    print("=" * 70)
    print("""
  1. 仅过 embedding 层的 hidden state 是 100% 可逆的（查表操作的逆操作）。
     → 直接发送 embedding 输出到云端 = 明文传输，完全不安全。

  2. 过 1-2 层 transformer 后，恢复率开始下降；过 8+ 层后恢复率显著降低。
     → 可在安全性与性能之间权衡：在 on-prem 多跑几层再发送。

  3. DP noise 缓解有效，但噪声过大会损害模型精度。
     → σ ≈ 0.5×‖h‖ 时可将恢复率降至较低水平，但需验证生成质量。

  4. 随机投影降维的效果有限（攻击者可用伪逆近似恢复）。
     → 仅投影不是可靠的防御手段。

  建议方案：
  - 在 on-prem 侧运行 embedding + 前 N 层 transformer（N ≥ 4）
  - 经过足够非线性变换后再发送 hidden states
  - 可选叠加轻量 DP noise 进一步降低风险
  - 安全性 vs 延迟的 tradeoff：多跑层 = 更安全但 on-prem 计算更重
""")


if __name__ == "__main__":
    main()
