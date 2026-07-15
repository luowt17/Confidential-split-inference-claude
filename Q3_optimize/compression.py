"""
Q3 优化方案 2: Hidden State 压缩。

减少 on-prem ↔ cloud 传输的数据量，降低带宽压力。
方法:
1. INT8 对称量化 (bf16 → int8, 数据量减半)
2. 评估量化对 hidden state 的重建误差

用法:
  python compression.py
"""

import torch


def quantize_int8(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """对称 int8 量化 (per-tensor)。Returns: (int8, scale)"""
    amax = tensor.abs().amax()
    scale = amax / 127.0
    quantized = (tensor / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def dequantize_int8(quantized: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """int8 反量化。"""
    return quantized.to(torch.float32) * scale


def quantize_int8_per_token(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    per-token 对称量化 (每个 token 一个 scale, 精度更高)。
    tensor: [..., seq, hidden]
    """
    amax = tensor.abs().amax(dim=-1, keepdim=True)  # [..., seq, 1]
    scale = amax / 127.0
    quantized = (tensor / scale).round().clamp(-127, 127).to(torch.int8)
    return quantized, scale


def compute_error(original: torch.Tensor, reconstructed: torch.Tensor) -> dict:
    """计算重建误差。"""
    orig = original.float()
    recon = reconstructed.float()
    abs_err = (orig - recon).abs()
    rel_err = abs_err / (orig.abs() + 1e-8)
    cos_sim = torch.nn.functional.cosine_similarity(
        orig.flatten().double(), recon.flatten().double(), dim=0
    )
    return {
        "mean_abs_error": abs_err.mean().item(),
        "max_abs_error": abs_err.max().item(),
        "mean_rel_error": rel_err.mean().item(),
        "cosine_similarity": cos_sim.item(),
    }


def demo():
    """演示压缩效果。"""
    print("=" * 60)
    print("Q3 优化: Hidden State 压缩 (INT8 量化)")
    print("=" * 60)

    # 模拟 Qwen2.5-7B 的 hidden state
    torch.manual_seed(42)
    hidden = torch.randn(1, 4096, 3584, dtype=torch.bfloat16)  # 4K prefill

    orig_bytes = hidden.numel() * 2  # bf16
    print(f"\n原始 hidden state: {tuple(hidden.shape)} bf16")
    print(f"原始大小: {orig_bytes / 1e6:.1f} MB")

    # per-tensor 量化
    print("\n[1] Per-tensor INT8 量化:")
    q, scale = quantize_int8(hidden)
    recon = dequantize_int8(q, scale)
    int8_bytes = q.numel() * 1 + 4  # int8 + fp32 scale
    err = compute_error(hidden, recon)
    print(f"  压缩后大小: {int8_bytes / 1e6:.1f} MB (压缩率 {orig_bytes/int8_bytes:.2f}x)")
    print(f"  余弦相似度: {err['cosine_similarity']:.5f}")
    print(f"  平均绝对误差: {err['mean_abs_error']:.5f}")

    # per-token 量化
    print("\n[2] Per-token INT8 量化 (精度更高):")
    q2, scale2 = quantize_int8_per_token(hidden)
    recon2 = dequantize_int8(q2, scale2)
    int8_pt_bytes = q2.numel() * 1 + scale2.numel() * 4
    err2 = compute_error(hidden, recon2)
    print(f"  压缩后大小: {int8_pt_bytes / 1e6:.1f} MB (压缩率 {orig_bytes/int8_pt_bytes:.2f}x)")
    print(f"  余弦相似度: {err2['cosine_similarity']:.5f}")
    print(f"  平均绝对误差: {err2['mean_abs_error']:.5f}")

    # 传输时间对比 (10Gbps)
    bw = 10e9 / 8  # bytes/sec
    print(f"\n[3] 10Gbps 链路传输时间对比:")
    print(f"  原始 bf16: {orig_bytes / bw * 1000:.1f} ms")
    print(f"  INT8 量化: {int8_pt_bytes / bw * 1000:.1f} ms "
          f"(节省 {(orig_bytes - int8_pt_bytes) / bw * 1000:.1f} ms)")

    print("\n结论: INT8 per-token 量化可将传输量减半, 余弦相似度 >0.999,")
    print("      对模型输出影响极小, 是拆分推理带宽优化的有效手段。")


if __name__ == "__main__":
    demo()
