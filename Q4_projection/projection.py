"""
Q4: 拆分推理性能预测脚本。

输入: 模型 / GPU / SLO / 网络参数
输出: 预测的 TTFT / TPOT / 最大请求率

建模基于 roofline 思想：
- Prefill: compute-bound (大 batch of tokens)
- Decode: memory-bound (逐 token，权重加载主导) + 网络延迟
- 拆分推理额外增加网络 round-trip

用法:
  python projection.py --model Qwen3-32B --gpu H20 --input-len 4096 \
      --ttft-slo 3.0 --tpot-slo 0.1
"""

import argparse
import json
import os
from dataclasses import dataclass


def load_specs(fname: str) -> dict:
    path = os.path.join(os.path.dirname(__file__), fname)
    with open(path) as f:
        return json.load(f)


@dataclass
class PredictionInputs:
    model: dict
    gpu: dict
    input_len: int
    output_len: int
    # 网络参数 (拆分推理)
    split_enabled: bool = True
    one_way_latency_ms: float = 2.5
    bandwidth_gbps: float = 10.0
    # 效率因子 (实测校准)
    mfu: float = 0.4              # Model FLOPs Utilization (prefill)
    mbu: float = 0.6             # Memory Bandwidth Utilization (decode)
    pipeline_factor: float = 1.0  # 请求级流水线并发度
    tp_size: int = 1             # 张量并行度 (云端 GPU 数)


def model_flops_per_token(model: dict) -> float:
    """每 token 的前向 FLOPs (2 * params for dense)。"""
    # 更精确: 2 * (attention + ffn) per layer
    L = model["num_layers"]
    H = model["hidden_size"]
    I = model["intermediate_size"]
    # attention: QKV proj + output proj (考虑 GQA)
    n_heads = model["num_attention_heads"]
    n_kv = model["num_kv_heads"]
    head_dim = H // n_heads
    q_dim = H
    kv_dim = n_kv * head_dim
    attn_flops = 2 * (q_dim + 2 * kv_dim) * H + 2 * H * q_dim  # QKV + out proj
    # ffn: gate + up + down (SwiGLU)
    ffn_flops = 2 * (3 * H * I)
    per_layer = attn_flops + ffn_flops
    return 2 * L * per_layer  # 2 for multiply-add


def model_weight_bytes(model: dict) -> float:
    """模型权重字节数 (用于 decode memory-bound 分析)。"""
    # 用 active params (MoE 情况)
    params = model.get("total_params_b", 7) * 1e9
    # MoE: DeepSeek-V3 实际激活 ~37B
    if "DeepSeek" in model["name"]:
        params = 37e9
    return params * model["dtype_bytes"]


def hidden_state_bytes(model: dict, num_tokens: int) -> float:
    """hidden state 传输字节数。"""
    return num_tokens * model["hidden_size"] * model["dtype_bytes"]


def predict(inp: PredictionInputs) -> dict:
    """预测 TTFT / TPOT / max RPS。"""
    model = inp.model
    gpu = inp.gpu

    gpu_flops = gpu["bf16_tflops"] * 1e12
    gpu_bw = gpu["mem_bandwidth_gbps"] * 1e9

    flops_per_token = model_flops_per_token(model)
    weight_bytes = model_weight_bytes(model)

    # 张量并行：TP 个 GPU 聚合算力与显存带宽 (忽略通信开销的理想上界)
    tp = max(1, inp.tp_size)
    agg_flops = gpu_flops * tp
    agg_bw = gpu_bw * tp

    # ===== Prefill (compute-bound) =====
    prefill_flops = flops_per_token * inp.input_len
    prefill_compute_s = prefill_flops / (agg_flops * inp.mfu)

    # ===== Decode (memory-bound: 每 token 加载全部权重) =====
    decode_compute_s = weight_bytes / (agg_bw * inp.mbu)

    # ===== 网络开销 (拆分推理) =====
    prefill_net_s = 0.0
    decode_net_s = 0.0
    if inp.split_enabled:
        latency = inp.one_way_latency_ms / 1000.0
        bw_bytes = inp.bandwidth_gbps * 1e9 / 8.0
        # prefill: 传输 input_len 个 hidden state, round-trip
        prefill_hidden = hidden_state_bytes(model, inp.input_len)
        prefill_net_s = 2 * (latency + prefill_hidden / bw_bytes)
        # decode: 每 token 传输 1 个 hidden state, round-trip
        decode_hidden = hidden_state_bytes(model, 1)
        decode_net_s = 2 * (latency + decode_hidden / bw_bytes)

    # ===== 汇总 =====
    ttft_s = prefill_compute_s + prefill_net_s
    tpot_s = decode_compute_s + decode_net_s

    # 最大请求率 (单请求端到端时间, 考虑流水线)
    e2e_s = ttft_s + inp.output_len * tpot_s
    # pipeline_factor 表示可并发处理的请求数（隐藏网络延迟）
    max_rps = inp.pipeline_factor / e2e_s

    return {
        "ttft_ms": ttft_s * 1000,
        "tpot_ms": tpot_s * 1000,
        "prefill_compute_ms": prefill_compute_s * 1000,
        "prefill_net_ms": prefill_net_s * 1000,
        "decode_compute_ms": decode_compute_s * 1000,
        "decode_net_ms": decode_net_s * 1000,
        "e2e_ms": e2e_s * 1000,
        "max_rps": max_rps,
        "flops_per_token_gflops": flops_per_token / 1e9,
        "weight_gb": weight_bytes / 1e9,
        "tp_size": tp,
    }


def check_slo(pred: dict, ttft_slo_s: float, tpot_slo_s: float) -> dict:
    """检查是否满足 SLO。"""
    ttft_ok = pred["ttft_ms"] / 1000 <= ttft_slo_s
    tpot_ok = pred["tpot_ms"] / 1000 <= tpot_slo_s
    return {
        "ttft_slo_met": ttft_ok,
        "tpot_slo_met": tpot_ok,
        "ttft_headroom_ms": ttft_slo_s * 1000 - pred["ttft_ms"],
        "tpot_headroom_ms": tpot_slo_s * 1000 - pred["tpot_ms"],
    }


def main():
    parser = argparse.ArgumentParser(description="拆分推理性能预测")
    parser.add_argument("--model", default="Qwen3-32B",
                        help="模型 (见 model_specs.json)")
    parser.add_argument("--gpu", default="H20", help="GPU (见 gpu_specs.json)")
    parser.add_argument("--input-len", type=int, default=4096)
    parser.add_argument("--output-len", type=int, default=256)
    parser.add_argument("--ttft-slo", type=float, default=3.0, help="TTFT SLO (秒)")
    parser.add_argument("--tpot-slo", type=float, default=0.1, help="TPOT SLO (秒)")
    parser.add_argument("--no-split", action="store_true", help="不使用拆分 (baseline)")
    parser.add_argument("--latency-ms", type=float, default=2.5)
    parser.add_argument("--bandwidth-gbps", type=float, default=10.0)
    parser.add_argument("--mfu", type=float, default=0.4)
    parser.add_argument("--mbu", type=float, default=0.6)
    parser.add_argument("--pipeline-factor", type=float, default=1.0)
    parser.add_argument("--tp-size", type=int, default=1, help="张量并行度 (云端 GPU 数)")
    args = parser.parse_args()

    models = load_specs("model_specs.json")
    gpus = load_specs("gpu_specs.json")

    if args.model not in models:
        raise SystemExit(f"未知模型: {args.model}. 可选: {list(models.keys())}")
    if args.gpu not in gpus:
        raise SystemExit(f"未知 GPU: {args.gpu}. 可选: {list(gpus.keys())}")

    inp = PredictionInputs(
        model=models[args.model],
        gpu=gpus[args.gpu],
        input_len=args.input_len,
        output_len=args.output_len,
        split_enabled=not args.no_split,
        one_way_latency_ms=args.latency_ms,
        bandwidth_gbps=args.bandwidth_gbps,
        mfu=args.mfu,
        mbu=args.mbu,
        pipeline_factor=args.pipeline_factor,
        tp_size=args.tp_size,
    )

    pred = predict(inp)
    slo = check_slo(pred, args.ttft_slo, args.tpot_slo)

    print("=" * 60)
    print(f"性能预测: {models[args.model]['name']} on {args.tp_size}× {gpus[args.gpu]['name']}")
    print("=" * 60)
    print(f"\n配置:")
    print(f"  输入长度: {args.input_len} tokens")
    print(f"  输出长度: {args.output_len} tokens")
    print(f"  拆分推理: {'是' if inp.split_enabled else '否 (baseline)'}")
    if inp.split_enabled:
        print(f"  网络: RTT={args.latency_ms*2}ms, BW={args.bandwidth_gbps}Gbps")
    print(f"  MFU={args.mfu}, MBU={args.mbu}, pipeline_factor={args.pipeline_factor}")

    print(f"\n模型特征:")
    print(f"  每 token FLOPs: {pred['flops_per_token_gflops']:.2f} GFLOPs")
    print(f"  权重大小: {pred['weight_gb']:.1f} GB")

    print(f"\n预测结果:")
    print(f"  TTFT: {pred['ttft_ms']:.1f} ms")
    print(f"    - prefill 计算: {pred['prefill_compute_ms']:.1f} ms")
    print(f"    - prefill 网络: {pred['prefill_net_ms']:.1f} ms")
    print(f"  TPOT: {pred['tpot_ms']:.2f} ms")
    print(f"    - decode 计算: {pred['decode_compute_ms']:.2f} ms")
    print(f"    - decode 网络: {pred['decode_net_ms']:.2f} ms")
    print(f"  端到端 ({args.output_len} tokens): {pred['e2e_ms']:.1f} ms")
    print(f"  最大请求率: {pred['max_rps']:.2f} req/s")

    print(f"\nSLO 检查 (TTFT≤{args.ttft_slo}s, TPOT≤{args.tpot_slo*1000:.0f}ms):")
    print(f"  TTFT: {'✓ 满足' if slo['ttft_slo_met'] else '✗ 超时'} "
          f"(余量 {slo['ttft_headroom_ms']:.1f}ms)")
    print(f"  TPOT: {'✓ 满足' if slo['tpot_slo_met'] else '✗ 超时'} "
          f"(余量 {slo['tpot_headroom_ms']:.2f}ms)")


if __name__ == "__main__":
    main()
