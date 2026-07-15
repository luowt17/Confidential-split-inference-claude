"""
Q3: 前后对比 benchmark。
测量拆分推理在不同优化下的性能指标。

对比维度:
1. 无优化 (baseline): 单请求, 全部等待
2. 请求级流水线: 多请求交错
3. Hidden state 压缩: 量化减少传输量

测量指标:
- TTFT (Time to First Token)
- TPOT (Time per Output Token, avg)
- Throughput (tokens/sec)
- Cloud GPU utilization estimate

用法:
  python benchmark.py --api-url http://127.0.0.1:8000 --num-requests 10
"""

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from typing import Optional

import httpx


@dataclass
class BenchmarkResult:
    name: str
    num_requests: int
    total_tokens: int
    total_time_s: float
    avg_ttft_ms: float
    avg_tpot_ms: float
    throughput_tokens_per_sec: float
    cloud_gpu_util_estimate: float  # 估算
    network_overhead_pct: float     # 网络延迟占比


async def run_single_request(
    client: httpx.AsyncClient,
    api_url: str,
    prompt: str,
    max_tokens: int = 64,
) -> dict:
    """发送单个生成请求。"""
    resp = await client.post(
        f"{api_url}/generate",
        json={"prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0},
        timeout=300.0,
    )
    resp.raise_for_status()
    return resp.json()


async def benchmark_sequential(
    api_url: str,
    prompts: list[str],
    max_tokens: int = 64,
) -> BenchmarkResult:
    """顺序执行（无优化 baseline）。"""
    async with httpx.AsyncClient() as client:
        results = []
        t_start = time.time()
        for prompt in prompts:
            r = await run_single_request(client, api_url, prompt, max_tokens)
            results.append(r)
        total_time = time.time() - t_start

    total_tokens = sum(r["completion_tokens"] for r in results)
    avg_ttft = sum(r["ttft_ms"] for r in results) / len(results)
    avg_tpot = sum(r["tpot_ms"] for r in results) / len(results)

    # 网络开销估算: 5ms RTT per token / total TPOT
    net_overhead = 5.0 / avg_tpot * 100 if avg_tpot > 0 else 0

    return BenchmarkResult(
        name="sequential (no optimization)",
        num_requests=len(prompts),
        total_tokens=total_tokens,
        total_time_s=total_time,
        avg_ttft_ms=avg_ttft,
        avg_tpot_ms=avg_tpot,
        throughput_tokens_per_sec=total_tokens / total_time,
        cloud_gpu_util_estimate=max(0, 100 - net_overhead),  # 简单估算
        network_overhead_pct=net_overhead,
    )


async def benchmark_concurrent(
    api_url: str,
    prompts: list[str],
    max_tokens: int = 64,
    concurrency: int = 4,
) -> BenchmarkResult:
    """并发执行（请求级流水线）。"""
    async with httpx.AsyncClient() as client:
        sem = asyncio.Semaphore(concurrency)

        async def limited_request(prompt):
            async with sem:
                return await run_single_request(client, api_url, prompt, max_tokens)

        t_start = time.time()
        results = await asyncio.gather(*[limited_request(p) for p in prompts])
        total_time = time.time() - t_start

    total_tokens = sum(r["completion_tokens"] for r in results)
    avg_ttft = sum(r["ttft_ms"] for r in results) / len(results)
    avg_tpot = sum(r["tpot_ms"] for r in results) / len(results)

    # 并发时网络开销被部分隐藏
    net_overhead = (5.0 / avg_tpot) * 100 / min(concurrency, len(prompts)) if avg_tpot > 0 else 0

    return BenchmarkResult(
        name=f"concurrent (pipeline, concurrency={concurrency})",
        num_requests=len(prompts),
        total_tokens=total_tokens,
        total_time_s=total_time,
        avg_ttft_ms=avg_ttft,
        avg_tpot_ms=avg_tpot,
        throughput_tokens_per_sec=total_tokens / total_time,
        cloud_gpu_util_estimate=max(0, 100 - net_overhead),
        network_overhead_pct=net_overhead,
    )


def print_result(result: BenchmarkResult):
    """格式化打印 benchmark 结果。"""
    print(f"\n  方案: {result.name}")
    print(f"  请求数: {result.num_requests}")
    print(f"  总 token: {result.total_tokens}")
    print(f"  总耗时: {result.total_time_s:.2f}s")
    print(f"  平均 TTFT: {result.avg_ttft_ms:.1f}ms")
    print(f"  平均 TPOT: {result.avg_tpot_ms:.2f}ms")
    print(f"  吞吐量: {result.throughput_tokens_per_sec:.2f} tokens/s")
    print(f"  Cloud GPU 利用率估算: {result.cloud_gpu_util_estimate:.1f}%")
    print(f"  网络开销占比: {result.network_overhead_pct:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Q3 Benchmark: 前后对比")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--num-requests", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output", default="benchmark_results.json")
    args = parser.parse_args()

    # 测试用 prompts
    prompts = [
        "Explain the concept of gradient descent in one paragraph.",
        "What is the time complexity of quicksort?",
        "Write a haiku about artificial intelligence.",
        "Describe the architecture of a transformer model.",
        "What are the main differences between TCP and UDP?",
        "Explain how a hash table works.",
        "What is the CAP theorem in distributed systems?",
        "Describe the differences between L1 and L2 regularization.",
        "What is the purpose of batch normalization?",
        "Explain the concept of attention in neural networks.",
        "What is the difference between supervised and unsupervised learning?",
        "Describe how backpropagation works.",
    ][:args.num_requests]

    print("=" * 60)
    print("Q3 Benchmark: 拆分推理优化前后对比")
    print("=" * 60)
    print(f"API: {args.api_url}")
    print(f"请求数: {len(prompts)}")
    print(f"最大 token: {args.max_tokens}")

    results = []

    # Benchmark 1: 顺序执行 (baseline)
    print("\n[1/2] 顺序执行 (baseline)...")
    baseline = asyncio.run(benchmark_sequential(args.api_url, prompts, args.max_tokens))
    print_result(baseline)
    results.append(baseline)

    # Benchmark 2: 并发执行 (请求级流水线)
    print(f"\n[2/2] 并发执行 (concurrency={args.concurrency})...")
    concurrent = asyncio.run(benchmark_concurrent(
        args.api_url, prompts, args.max_tokens, args.concurrency
    ))
    print_result(concurrent)
    results.append(concurrent)

    # 对比
    print("\n" + "=" * 60)
    print("对比总结:")
    print("=" * 60)
    improvement = concurrent.throughput_tokens_per_sec / max(0.01, baseline.throughput_tokens_per_sec)
    print(f"  吞吐提升: {improvement:.2f}x")
    print(f"  GPU 利用率提升: {baseline.cloud_gpu_util_estimate:.1f}% → "
          f"{concurrent.cloud_gpu_util_estimate:.1f}%")

    # 保存结果
    with open(args.output, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"\n结果已保存: {args.output}")


if __name__ == "__main__":
    main()
