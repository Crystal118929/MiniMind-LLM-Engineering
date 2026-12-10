import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

with open("results/benchmark/benchmark_summary.json", encoding="utf-8") as f:
    data = json.load(f)

names = ["Pretrain", "Full SFT", "SFT + LoRA"]
keys = ["Pretrain", "Full_SFT", "Full_SFT_LoRA"]
items = {x["model"]: x for x in data}

os.makedirs("results/figures", exist_ok=True)

plt.rcParams["font.sans-serif"] = [
    "Noto Sans CJK SC", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False

# 图1：吞吐量
values = [items[k]["mean_decode_tokens_per_second"] for k in keys]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(names, values)
ax.set_ylabel("Decode Tokens/s")
ax.set_title("MiniMind Inference Throughput")
ax.bar_label(bars, fmt="%.2f")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig("results/figures/throughput.png", dpi=200)
plt.close(fig)

# 图2：TTFT
values = [items[k]["mean_ttft_seconds"] * 1000 for k in keys]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(names, values)
ax.set_ylabel("TTFT (ms)")
ax.set_title("MiniMind Time to First Token")
ax.bar_label(bars, fmt="%.2f ms")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig("results/figures/ttft.png", dpi=200)
plt.close(fig)

# 图3：权重大小
values = [items[k]["total_model_size_mb"] for k in keys]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(names, values)
ax.set_ylabel("Model Size (MB)")
ax.set_title("Model Weight Storage Comparison")
ax.bar_label(bars, fmt="%.2f MB")
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
fig.savefig("results/figures/model_size.png", dpi=200)
plt.close(fig)

print("图表生成完成：")
for name in ["throughput.png", "ttft.png", "model_size.png"]:
    print("results/figures/" + name)
