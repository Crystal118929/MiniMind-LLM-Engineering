import os
import sys
import json
import torch
import csv

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
sys.path.insert(0, ROOT)

from transformers import AutoTokenizer
from model.model_minimind import (
    MiniMindConfig,
    MiniMindForCausalLM
)

DEVICE = "cuda:0"

tokenizer = AutoTokenizer.from_pretrained("model")

model = MiniMindForCausalLM(
    MiniMindConfig(
        hidden_size=768,
        num_hidden_layers=8,
        use_moe=False
    )
)

state = torch.load(
    "out/pretrain_768.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state, strict=True)
model = model.to(DEVICE).eval()

# 逐步添加约束，保持每一步以前的文本不变
stages = [
    ("P0_base", "请实现快速排序。"),
    ("P1_signature", "函数签名必须是 def quick_sort(arr):。"),
    ("P2_no_builtin", "不能使用 sorted()、sort() 或其他内置排序函数。"),
    ("P3_algorithm", "必须使用快速排序算法。"),
    ("P4_edge_cases", "支持空列表、重复元素和负数。"),
    ("P5_return", "返回排序后的新列表。"),
    ("P6_format", "只输出完整 Python 代码，不要解释。")
]

prompt = ""
results = []

for name, addition in stages:
    prompt += addition

    ids = [tokenizer.bos_token_id] + tokenizer(
        prompt,
        add_special_tokens=False
    ).input_ids

    inputs = torch.tensor(
        [ids],
        dtype=torch.long,
        device=DEVICE
    )

    with torch.inference_mode():
        output = model(input_ids=inputs)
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
            "id": tid,
            "probability": float(prob)
        }
        for tid, prob in zip(
            top_ids.tolist(),
            top_probs.tolist()
        )
    ]

    record = {
        "stage": name,
        "addition": addition,
        "input_tokens": len(ids),
        "eos_probability": eos_prob,
        "eos_rank": eos_rank,
        "top5": top_tokens
    }

    results.append(record)

    print(
        f"{name:16s} | "
        f"tokens={len(ids):3d} | "
        f"EOS={eos_prob:.6f} | "
        f"rank={eos_rank}"
    )

os.makedirs("results", exist_ok=True)

with open(
    "results/prompt_ablation.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

with open(
    "results/prompt_ablation.csv",
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "stage",
            "addition",
            "input_tokens",
            "eos_probability",
            "eos_rank"
        ]
    )
    writer.writeheader()

    for item in results:
        writer.writerow({
            k: item[k]
            for k in writer.fieldnames
        })

print("\n结果已保存：")
print("results/prompt_ablation.json")
print("results/prompt_ablation.csv")
