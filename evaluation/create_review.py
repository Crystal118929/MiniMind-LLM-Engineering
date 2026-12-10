import json
import csv
import random

random.seed(42)

with open("results/evaluation_results.json", encoding="utf-8") as f:
    results = json.load(f)

rows = []

for item in results:
    rows.append({
        "model": item["model"],
        "id": item["id"],
        "category": item["category"],
        "prompt": item["prompt"],
        "response": item["response"],
        "correctness_0_2": "",
        "instruction_0_2": "",
        "completeness_0_2": "",
        "notes": ""
    })

random.shuffle(rows)

with open(
    "results/manual_review.csv",
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("人工评分表生成成功")
print("样本数量:", len(rows))
print("文件: results/manual_review.csv")
