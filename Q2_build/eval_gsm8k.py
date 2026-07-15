"""
GSM8K 评测：通过拆分推理 API 运行 GSM8K，对比准确率。

用法:
  python eval_gsm8k.py --api-url http://127.0.0.1:8000 --num-samples 50
"""

import argparse
import json
import re
import time

import httpx


def extract_answer(text: str) -> str:
    """从生成文本中提取最终数字答案。"""
    # GSM8K 答案通常在 #### 后，或最后一个数字
    if "####" in text:
        after = text.split("####")[-1]
        nums = re.findall(r"-?[\d,]+\.?\d*", after)
        if nums:
            return nums[0].replace(",", "").rstrip(".")
    # 回退：取最后一个数字
    nums = re.findall(r"-?[\d,]+\.?\d*", text)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return ""


def extract_gold(answer: str) -> str:
    """从 GSM8K gold answer 提取数字。"""
    after = answer.split("####")[-1]
    nums = re.findall(r"-?[\d,]+\.?\d*", after)
    return nums[0].replace(",", "").rstrip(".") if nums else ""


GSM8K_PROMPT = """Solve this math problem step by step. End your answer with "#### <number>".

Question: {question}

Answer:"""


def main():
    parser = argparse.ArgumentParser(description="GSM8K evaluation via split inference API")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--output", default="gsm8k_split_results.json")
    args = parser.parse_args()

    print(f"加载 GSM8K 数据集...")
    from datasets import load_dataset
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    samples = dataset.select(range(min(args.num_samples, len(dataset))))

    print(f"评测 {len(samples)} 条样本 (API: {args.api_url})")
    print("-" * 60)

    client = httpx.Client(timeout=300.0)
    correct = 0
    results = []
    total_ttft = 0.0
    total_tpot = 0.0
    t_start = time.time()

    for i, sample in enumerate(samples):
        question = sample["question"]
        gold = extract_gold(sample["answer"])

        prompt = GSM8K_PROMPT.format(question=question)
        try:
            resp = client.post(
                f"{args.api_url}/generate",
                json={"prompt": prompt, "max_tokens": args.max_tokens, "temperature": 0.0},
            )
            resp.raise_for_status()
            data = resp.json()
            generated = data["text"]
            pred = extract_answer(generated)
            total_ttft += data.get("ttft_ms", 0)
            total_tpot += data.get("tpot_ms", 0)
        except Exception as e:
            print(f"  [{i+1}] 请求失败: {e}")
            generated = ""
            pred = ""

        is_correct = (pred == gold) and pred != ""
        correct += int(is_correct)
        results.append({
            "question": question,
            "gold": gold,
            "pred": pred,
            "correct": is_correct,
            "generated": generated[:200],
        })

        status = "✓" if is_correct else "✗"
        print(f"  [{i+1}/{len(samples)}] {status} pred={pred} gold={gold}")

    elapsed = time.time() - t_start
    accuracy = correct / len(samples)

    print("-" * 60)
    print(f"准确率: {accuracy*100:.2f}% ({correct}/{len(samples)})")
    print(f"平均 TTFT: {total_ttft/len(samples):.1f}ms")
    print(f"平均 TPOT: {total_tpot/len(samples):.1f}ms")
    print(f"总耗时: {elapsed:.1f}s")

    with open(args.output, "w") as f:
        json.dump({
            "accuracy": accuracy,
            "correct": correct,
            "total": len(samples),
            "avg_ttft_ms": total_ttft / len(samples),
            "avg_tpot_ms": total_tpot / len(samples),
            "elapsed_s": elapsed,
            "mode": "split_inference",
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"结果已保存: {args.output}")


if __name__ == "__main__":
    main()
