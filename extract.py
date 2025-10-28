"""
随机抽样 Chinese-medical-QA 数据集为 6000 条，输出到 data/processed。
输入： data/raw/chinese_medical_qa.jsonl （或 Chinese-medical-QA.json）
输出： data/processed/train_type0_sample6000.jsonl
"""

import os, json, random
from pathlib import Path

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
INPUT_FILES = [
    "chinese_medical_qa.jsonl",
    "Chinese-medical-QA.jsonl",
    "Chinese-medical-QA.json"
]
OUTPUT_FILE = os.path.join(OUT_DIR, "train_type0_sample6000.jsonl")
SAMPLE_SIZE = 6000

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "data" in data:
        data = data["data"]
    return data

def find_input_file():
    for fn in INPUT_FILES:
        p = os.path.join(RAW_DIR, fn)
        if os.path.isfile(p):
            print(f"📂 找到输入文件: {p}")
            return p
    raise FileNotFoundError("未在 data/raw 下找到 Chinese-medical-QA.(json/jsonl)")

def main():
    random.seed(42)
    src = find_input_file()
    ext = os.path.splitext(src)[1].lower()
    data = load_jsonl(src) if ext == ".jsonl" else load_json(src)

    print(f"📊 原始数据条数: {len(data)}")

    # 确保格式规范
    normalized = []
    for d in data:
        ins = str(d.get("instruction", d.get("question", ""))).strip()
        outp = str(d.get("output", d.get("answer", ""))).strip()
        if not ins or not outp:
            continue
        normalized.append({
            "instruction": ins,
            "input": "",
            "output": outp,
            "task_type": 0
        })

    n = len(normalized)
    print(f"✅ 规范化后剩余: {n} 条")

    # 抽样
    sample_n = min(SAMPLE_SIZE, n)
    sampled = random.sample(normalized, sample_n)
    print(f"🎯 抽取样本: {sample_n} 条")

    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in sampled:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"💾 已保存到: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
