"""
GSM8K Baseline 评测：单机完整模型（无拆分），用于对比。

用法:
  python eval_baseline.py --model Qwen/Qwen2.5-7B-Instruct --num-samples 50
"""

import argparse
import json
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_answer(text: str) -> str:
    """从生成文本中提取最终数字答案。"""
    if "####" in text:
        after = text.split("####")[-1]
        nums = re.findall(r"-?[\d,]+\.?\d*", after)
        if nums:
            return nums[0].replace(",", "").rstrip(".")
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
    parser = argparse.ArgumentParser(description="GSM8K baseline evaluation (monolithic model)")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="gsm8k_baseline_results.json")
    args = parser.parse_args()

    print(f"加载模型: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16,
        device_map=args.device, trust_remote_code=True,
    )
    model.eval()

    print(f"加载 GSM8K 数据集...")
    from datasets import load_dataset
    dataset = load_dataset("openai/gsm8k", "main", split="test")
    samples = dataset.select(range(min(args.num_samples, len(dataset))))

    print(f"评测 {len(samples)} 条样本 (baseline, device={args.device})")
    print("-" * 60)

    correct = 0
    results = []
    t_start = time.time()

    for i, sample in enumerate(samples):
        question = sample["question"]
        gold = extract_gold(sample["answer"])

        # 应用 chat template (transformers 5.x 返回 BatchEncoding dict)
        messages = [{"role": "user", "content": GSM8K_PROMPT.format(question=question)}]
        encoded = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        input_ids = encoded["input_ids"].to(args.device)

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=args.max_tokens,
                do_sample=False,  # greedy
                temperature=None,
                top_p=None,
            )

        generated_ids = output[0, input_ids.shape[1]:]
        generated = tokenizer.decode(generated_ids, skip_special_tokens=True)
        pred = extract_answer(generated)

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
    print(f"总耗时: {elapsed:.1f}s")

    with open(args.output, "w") as f:
        json.dump({
            "accuracy": accuracy,
            "correct": correct,
            "total": len(samples),
            "elapsed_s": elapsed,
            "mode": "baseline_monolithic",
            "model": args.model,
            "results": results,
        }, f, indent=2, ensure_ascii=False)
    print(f"结果已保存: {args.output}")


if __name__ == "__main__":
    main()
