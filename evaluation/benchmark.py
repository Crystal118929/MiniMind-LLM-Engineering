import os
import sys
import json
import csv
import time
import gc
import statistics
import argparse
from types import SimpleNamespace

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from eval_llm import init_model


class FirstTokenStreamer:
    """记录首次生成 Token 的时间，不记录初始 Prompt。"""

    def __init__(self):
        self.first_token_time = None
        self.calls = 0

    def put(self, value):
        self.calls += 1
        # 第一次 put 是输入 Prompt，第二次才是生成的第一个 Token
        if self.calls == 2:
            self.first_token_time = time.perf_counter()

    def end(self):
        pass


def percentile(values, p):
    values = sorted(values)
    if not values:
        return 0.0
    index = min(int((len(values) - 1) * p), len(values) - 1)
    return values[index]


def file_size(path):
    return os.path.getsize(path) / (1024 ** 2)


def run_model(name, weight, lora_weight, rank, args):
    print(f"\n{'=' * 60}")
    print(f"Benchmark: {name}")
    print("=" * 60)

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

    # 所有模型使用相同的 Chat Template 输入
    messages = [{
        "role": "user",
        "content": (
            "请解释 Transformer 中 Self-Attention 的工作原理，"
            "并说明 Query、Key、Value 的作用。"
        )
    }]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        open_thinking=False
    )

    inputs = tokenizer(
        prompt,
        add_special_tokens=False,
        return_tensors="pt"
    ).to(args.device)

    input_tokens = inputs["input_ids"].shape[1]

    print("Input tokens:", input_tokens)
    print("Warmup:", args.warmup)
    print("Runs:", args.runs)
    print("Max new tokens:", args.max_new_tokens)

    # GPU 显存基准
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_memory = torch.cuda.memory_allocated()

    def inference(max_tokens):
        streamer = FirstTokenStreamer()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():
            output = model.generate(
                inputs=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=max_tokens,
                do_sample=False,
                use_cache=True,
                repetition_penalty=1.0,
                eos_token_id=tokenizer.eos_token_id,
                streamer=streamer
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end = time.perf_counter()

        generated = output[0, input_tokens:]
        token_count = len(generated)

        ttft = (
            streamer.first_token_time - start
            if streamer.first_token_time is not None
            else end - start
        )

        return {
            "latency": end - start,
            "ttft": ttft,
            "tokens": token_count,
            "eos": (
                token_count > 0 and
                generated[-1].item() == tokenizer.eos_token_id
            ),
            "response": tokenizer.decode(
                generated,
                skip_special_tokens=True
            )
        }

    # 预热，不计入正式成绩
    for i in range(args.warmup):
        result = inference(32)
        print(
            f"Warmup {i+1}/{args.warmup}: "
            f"{result['tokens']} tokens"
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_memory = torch.cuda.memory_allocated()

    records = []

    # 正式测试
    for i in range(args.runs):
        result = inference(args.max_new_tokens)

        decode_time = max(
            result["latency"] - result["ttft"], 1e-6
        )

        result["decode_tps"] = result["tokens"] / decode_time
        result["run"] = i + 1

        records.append(result)

        print(
            f"Run {i+1:02d}/{args.runs} | "
            f"Tokens={result['tokens']:3d} | "
            f"TTFT={result['ttft']:.4f}s | "
            f"Latency={result['latency']:.4f}s | "
            f"Decode={result['decode_tps']:.2f} tok/s | "
            f"EOS={result['eos']}"
        )

    latencies = [x["latency"] for x in records]
    ttfts = [x["ttft"] for x in records]

    total_tokens = sum(x["tokens"] for x in records)
    total_decode_time = sum(
        max(x["latency"] - x["ttft"], 0)
        for x in records
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_memory = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
    else:
        peak_memory = 0
        peak_reserved = 0

    # 模型文件大小
    base_path = f"out/{weight}_768.pth"
    base_size = file_size(base_path)

    adapter_size = 0
    if lora_weight != "None":
        adapter_size = file_size(
            f"out/{lora_weight}_768.pth"
        )

    summary = {
        "model": name,
        "input_tokens": input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "runs": args.runs,
        "mean_latency_seconds": statistics.mean(latencies),
        "median_latency_seconds": statistics.median(latencies),
        "p95_latency_seconds": percentile(latencies, 0.95),
        "mean_ttft_seconds": statistics.mean(ttfts),
        "mean_decode_tokens_per_second": (
            total_tokens / total_decode_time
            if total_decode_time > 0 else 0
        ),
        "mean_generated_tokens": statistics.mean(
            [x["tokens"] for x in records]
        ),
        "eos_rate": sum(x["eos"] for x in records) / len(records),
        "truncated_rate": sum(
            x["tokens"] >= args.max_new_tokens for x in records
        ) / len(records),
        "peak_gpu_memory_mb": peak_memory / 1024**2,
        "incremental_peak_memory_mb": (
            peak_memory - base_memory
        ) / 1024**2,
        "peak_reserved_memory_mb": peak_reserved / 1024**2,
        "base_model_size_mb": base_size,
        "adapter_size_mb": adapter_size,
        "total_model_size_mb": base_size + adapter_size
    }

    print("\nSummary:")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    del model, tokenizer
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary, records


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--max_new_tokens", type=int, default=128)

    parser.add_argument(
        "--output_dir",
        default="results/benchmark"
    )

    args = parser.parse_args()

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA is unavailable")

    os.makedirs(args.output_dir, exist_ok=True)

    models = [
        ("Pretrain", "pretrain", "None", 0),
        ("Full_SFT", "full_sft", "None", 0),
        ("Full_SFT_LoRA", "full_sft", "lora_pipeline", 8)
    ]

    summaries = []
    all_records = []

    for config in models:
        summary, records = run_model(*config, args)
        summaries.append(summary)

        for record in records:
            all_records.append({
                "model": config[0],
                **record
            })

    with open(
        f"{args.output_dir}/benchmark_summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)

    with open(
        f"{args.output_dir}/benchmark_runs.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(all_records[0].keys())
        )
        writer.writeheader()
        writer.writerows(all_records)

    with open(
        f"{args.output_dir}/benchmark_summary.csv",
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(summaries[0].keys())
        )
        writer.writeheader()
        writer.writerows(summaries)

    print("\n========== BENCHMARK COMPLETE ==========")
    print("Results:", args.output_dir)


if __name__ == "__main__":
    main()
