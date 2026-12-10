import os
import sys
import json
import csv
import gc
import torch
from types import SimpleNamespace

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from eval_llm import init_model

DEVICE = "cuda:0"

# 累积式 Prompt 消融，和之前 Pretrain 实验保持一致
stages = [
    ("P0_base", "请实现快速排序。"),
    ("P1_signature", "函数签名必须是 def quick_sort(arr):。"),
    ("P2_no_builtin", "不能使用 sorted()、sort() 或其他内置排序函数。"),
    ("P3_algorithm", "必须使用快速排序算法。"),
    ("P4_edge_cases", "支持空列表、重复元素和负数。"),
    ("P5_return", "返回排序后的新列表。"),
    ("P6_format", "只输出完整 Python 代码，不要解释。")
]

models = [
    ("Pretrain", "pretrain", "None", 0),
    ("Full_SFT", "full_sft", "None", 0),
    ("Full_SFT_LoRA", "full_sft", "lora_pipeline", 8)
]

all_results = []

for model_name, weight, lora_weight, rank in models:

    print(f"\n========== {model_name} ==========")

    args = SimpleNamespace(
        load_from="model",
        save_dir="out",
        weight=weight,
        lora_weight=lora_weight,
        lora_rank=rank,
        hidden_size=768,
        num_hidden_layers=8,
        use_moe=0,
        inference_rope_scaling=False,
        device=DEVICE
    )

    model, tokenizer = init_model(args)

    prompt = ""

    for stage, addition in stages:
        prompt += addition

        if weight == "pretrain":
            text = tokenizer.bos_token + prompt
        else:
            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                open_thinking=False
            )

        inputs = tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.inference_mode():
            output = model(input_ids=inputs["input_ids"])
            logits = output.logits[0, -1].float()
            probs = torch.softmax(logits, dim=-1)

        eos_prob = probs[tokenizer.eos_token_id].item()

        eos_rank = (
            int((logits > logits[tokenizer.eos_token_id]).sum().item())
            + 1
        )

        top_probs, top_ids = torch.topk(probs, k=5)

        top_tokens = [
            {
                "token": tokenizer.decode([tid]),
                "id": int(tid),
                "probability": float(prob)
            }
            for tid, prob in zip(
                top_ids.tolist(), top_probs.tolist()
            )
        ]

        record = {
            "model": model_name,
            "stage": stage,
            "input_tokens": int(inputs["input_ids"].shape[1]),
            "eos_probability": eos_prob,
            "eos_rank": eos_rank,
            "top5": top_tokens
        }

        all_results.append(record)

        print(
            f"{stage:16s} | "
            f"tokens={record['input_tokens']:3d} | "
            f"EOS={eos_prob:.6f} | "
            f"rank={eos_rank}"
        )

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()

os.makedirs("results", exist_ok=True)

with open(
    "results/eos_model_comparison.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(all_results, f, ensure_ascii=False, indent=2)

with open(
    "results/eos_model_comparison.csv",
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "model",
            "stage",
            "input_tokens",
            "eos_probability",
            "eos_rank"
        ]
    )
    writer.writeheader()

    for item in all_results:
        writer.writerow({
            k: item[k] for k in writer.fieldnames
        })

print("\n三模型 EOS 对照实验完成")
print("结果: results/eos_model_comparison.json")
print("结果: results/eos_model_comparison.csv")
