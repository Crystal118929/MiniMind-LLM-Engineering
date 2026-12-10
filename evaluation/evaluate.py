import os
import sys
import json
import csv
import time
import gc
import argparse
from collections import Counter
from types import SimpleNamespace

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from eval_llm import init_model
from trainer.trainer_utils import setup_seed


def repetition_ratio(text, n=4):
    """统计重复 n-gram 比例，仅作为重复生成的辅助指标。"""
    words = list(text)
    if len(words) < n:
        return 0.0

    grams = [tuple(words[i:i+n]) for i in range(len(words)-n+1)]
    if not grams:
        return 0.0

    return 1.0 - len(set(grams)) / len(grams)


def load_cases(path):
    cases = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))
    return cases


def evaluate_model(model_name, weight, lora_weight, rank, cases, args):
    print(f"\n========== Evaluating {model_name} ==========")

    model_args = SimpleNamespace(
        load_from="model",
        save_dir="out",
        weight=weight,
        lora_weight=lora_weight,
        lora_rank=rank,
        hidden_size=768,
        num_hidden_layers=8,
        use_moe=0,
        inference_rope_scaling=False,
        device=args.device
    )

    model, tokenizer = init_model(model_args)

    results = []

    for index, case in enumerate(cases, 1):
        prompt = case["prompt"]

        if weight == "pretrain":
            model_input = tokenizer.bos_token + prompt
        else:
            messages = [{"role": "user", "content": prompt}]
            model_input = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                open_thinking=False
            )

        inputs = tokenizer(
            model_input,
            return_tensors="pt",
            truncation=True
        ).to(args.device)

        setup_seed(args.seed)

        start = time.perf_counter()

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.0
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )

        token_count = len(generated_ids)
        speed = token_count / elapsed if elapsed > 0 else 0

        record = {
            "model": model_name,
            "id": case["id"],
            "category": case["category"],
            "prompt": prompt,
            "expected": case["expected"],
            "response": answer,
            "generation_tokens": token_count,
            "latency_seconds": round(elapsed, 4),
            "tokens_per_second": round(speed, 2),
            "repetition_ratio": round(repetition_ratio(answer), 4)
        }

        results.append(record)

        print(
            f"[{index}/{len(cases)}] {case['id']} | "
            f"{elapsed:.2f}s | {speed:.2f} tokens/s"
        )

    del model
    del tokenizer
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test_file",
        default="evaluation/test_cases.jsonl"
    )
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cases = load_cases(args.test_file)
    print(f"Loaded {len(cases)} test cases.")

    model_configs = [
        ("Pretrain", "pretrain", "None", 0),
        ("Full_SFT", "full_sft", "None", 0),
        ("Full_SFT_LoRA", "full_sft", "lora_pipeline", 8)
    ]

    all_results = []

    for name, weight, lora_weight, rank in model_configs:
        results = evaluate_model(
            name, weight, lora_weight, rank, cases, args
        )
        all_results.extend(results)

    json_path = os.path.join(
        args.output_dir, "evaluation_results.json"
    )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            all_results,
            f,
            ensure_ascii=False,
            indent=2
        )

    csv_path = os.path.join(
        args.output_dir, "evaluation_results.csv"
    )

    if all_results:
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(all_results[0].keys())
            )
            writer.writeheader()
            writer.writerows(all_results)

    summary = {}

    for name, _, _, _ in model_configs:
        records = [x for x in all_results if x["model"] == name]

        summary[name] = {
            "samples": len(records),
            "mean_latency_seconds": round(
                sum(x["latency_seconds"] for x in records) /
                max(len(records), 1), 4
            ),
            "mean_tokens_per_second": round(
                sum(x["tokens_per_second"] for x in records) /
                max(len(records), 1), 2
            ),
            "mean_repetition_ratio": round(
                sum(x["repetition_ratio"] for x in records) /
                max(len(records), 1), 4
            )
        }

    summary_path = os.path.join(
        args.output_dir, "evaluation_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n========== Evaluation Summary ==========")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved: {json_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
