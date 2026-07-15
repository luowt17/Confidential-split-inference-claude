"""
Q4: 预测-实测校准。
用 Q2/Q3 的实测数据校准预测模型的 MFU/MBU 参数。

用法:
  python calibrate.py --measured-ttft-ms 150 --measured-tpot-ms 35 \
      --input-len 128 --output-len 64
"""

import argparse
import json
import os
from dataclasses import asdict

from projection import PredictionInputs, predict, load_specs, check_slo


def calibrate(
    measured_ttft_ms: float,
    measured_tpot_ms: float,
    model_name: str,
    gpu_name: str,
    input_len: int,
    split_enabled: bool = True,
    latency_ms: float = 2.5,
    bandwidth_gbps: float = 10.0,
) -> dict:
    """
    反推 MFU 和 MBU 使预测匹配实测。

    TTFT = prefill_compute / (GPU_FLOPS * MFU) + net_overhead
    → MFU = prefill_compute / ((TTFT - net_overhead) * GPU_FLOPS)

    TPOT = weight_bytes / (GPU_BW * MBU) + net_overhead
    → MBU = weight_bytes / ((TPOT - net_overhead) * GPU_BW)
    """
    models = load_specs("model_specs.json")
    gpus = load_specs("gpu_specs.json")
    model = models[model_name]
    gpu = gpus[gpu_name]

    from projection import model_flops_per_token, model_weight_bytes, hidden_state_bytes

    gpu_flops = gpu["bf16_tflops"] * 1e12
    gpu_bw = gpu["mem_bandwidth_gbps"] * 1e9

    # 网络开销
    if split_enabled:
        lat = latency_ms / 1000.0
        bw = bandwidth_gbps * 1e9 / 8.0
        prefill_net = 2 * (lat + hidden_state_bytes(model, input_len) / bw)
        decode_net = 2 * (lat + hidden_state_bytes(model, 1) / bw)
    else:
        prefill_net = 0.0
        decode_net = 0.0

    # 反推 MFU: measured_ttft = compute/MFU + net → MFU = compute / (ttft - net)
    flops_per_token = model_flops_per_token(model)
    prefill_compute = flops_per_token * input_len  # total prefill FLOPs
    ttft_compute_s = (measured_ttft_ms / 1000.0) - prefill_net
    if ttft_compute_s > 0:
        calibrated_mfu = prefill_compute / (ttft_compute_s * gpu_flops)
    else:
        calibrated_mfu = 1.0  # 网络主导

    # 反推 MBU: measured_tpot = weight/MBU/BW + net → MBU = weight / ((tpot - net) * BW)
    weight_bytes = model_weight_bytes(model)
    tpot_compute_s = (measured_tpot_ms / 1000.0) - decode_net
    if tpot_compute_s > 0:
        calibrated_mbu = weight_bytes / (tpot_compute_s * gpu_bw)
    else:
        calibrated_mbu = 1.0

    return {
        "calibrated_mfu": min(calibrated_mfu, 1.0),
        "calibrated_mbu": min(calibrated_mbu, 1.0),
        "measured_ttft_ms": measured_ttft_ms,
        "measured_tpot_ms": measured_tpot_ms,
        "prefill_net_ms": prefill_net * 1000,
        "decode_net_ms": decode_net * 1000,
        "ttft_compute_only_ms": ttft_compute_s * 1000,
        "tpot_compute_only_ms": tpot_compute_s * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description="Q4 Calibration: 预测-实测校准")
    parser.add_argument("--measured-ttft-ms", type=float, default=150.0,
                        help="Q2/Q3 实测 TTFT (ms)")
    parser.add_argument("--measured-tpot-ms", type=float, default=35.0,
                        help="Q2/Q3 实测 TPOT (ms)")
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--model", default="Qwen2.5-7B")
    parser.add_argument("--gpu", default="RTX3090")
    parser.add_argument("--split", action="store_true", default=True)
    parser.add_argument("--no-split", action="store_true")
    parser.add_argument("--latency-ms", type=float, default=2.5)
    parser.add_argument("--bandwidth-gbps", type=float, default=10.0)
    args = parser.parse_args()

    split = not args.no_split

    print("=" * 60)
    print("Q4: 预测-实测校准")
    print("=" * 60)
    print(f"\n实测数据 ({args.model} on {args.gpu}):")
    print(f"  TTFT: {args.measured_ttft_ms:.1f} ms (input_len={args.input_len})")
    print(f"  TPOT: {args.measured_tpot_ms:.2f} ms")
    print(f"  拆分推理: {'是' if split else '否'}")

    # 校准
    cal = calibrate(
        measured_ttft_ms=args.measured_ttft_ms,
        measured_tpot_ms=args.measured_tpot_ms,
        model_name=args.model,
        gpu_name=args.gpu,
        input_len=args.input_len,
        split_enabled=split,
        latency_ms=args.latency_ms,
        bandwidth_gbps=args.bandwidth_gbps,
    )

    print(f"\n校准结果:")
    print(f"  MFU (prefill): {cal['calibrated_mfu']:.3f}")
    print(f"  MBU (decode):  {cal['calibrated_mbu']:.3f}")
    print(f"  网络开销: TTFT +{cal['prefill_net_ms']:.1f}ms, TPOT +{cal['decode_net_ms']:.2f}ms")

    # 用校准后的参数外推大模型
    print("\n" + "=" * 60)
    print("校准后外推到大模型:")
    print("=" * 60)

    models = load_specs("model_specs.json")
    gpus = load_specs("gpu_specs.json")

    targets = [
        ("Qwen3-32B", "H20"),
        ("Qwen3-32B", "910B"),
        ("DeepSeek-V3", "H20"),
    ]

    for model_name, gpu_name in targets:
        if model_name not in models or gpu_name not in gpus:
            continue
        inp = PredictionInputs(
            model=models[model_name],
            gpu=gpus[gpu_name],
            input_len=4096,
            output_len=256,
            split_enabled=True,
            one_way_latency_ms=args.latency_ms,
            bandwidth_gbps=args.bandwidth_gbps,
            mfu=cal["calibrated_mfu"],
            mbu=cal["calibrated_mbu"],
            pipeline_factor=1.0,
        )
        pred = predict(inp)
        slo = check_slo(pred, 3.0, 0.1)
        print(f"\n  {model_name} on {gpu_name}:")
        print(f"    TTFT: {pred['ttft_ms']:.1f}ms "
              f"({'✓' if slo['ttft_slo_met'] else '✗'} ≤3s)")
        print(f"    TPOT: {pred['tpot_ms']:.2f}ms "
              f"({'✓' if slo['tpot_slo_met'] else '✗'} ≤100ms)")
        print(f"    Max RPS: {pred['max_rps']:.3f}")


if __name__ == "__main__":
    main()
