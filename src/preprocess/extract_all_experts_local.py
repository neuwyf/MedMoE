"""
本地多专家合并器（不联网）。将 data/raw 下的四类文件合并为 train/val。
期望：
  0: chinese_medical_qa.jsonl
  1: psychology_qa.jsonl
  2: nutrition_qa.jsonl
  3: recommend_qa.jsonl
用法：
  python src/preprocess/extract_all_experts_local.py --s0 8000 --s1 5000 --s2 5000 --s3 4000 --train_ratio 0.95
输出：data/processed/train_all.jsonl / val_all.jsonl
"""
import os, json, argparse, random
from pathlib import Path

RAW="../../data/raw"; OUT="../../data/processed"
FILES={0:"chinese_medical_qa.jsonl",1:"psychology_qa.jsonl",2:"nutrition_qa.jsonl",3:"recommend_qa.jsonl"}

def read_jsonl(p):
    for line in open(p,"r",encoding="utf-8"):
        line=line.strip()
        if not line: continue
        yield json.loads(line)

def load_cat(tt, k):
    path=os.path.join(RAW, FILES[tt])
    if not os.path.isfile(path):
        print(f"⚠️ 缺失 {path}，跳过")
        return []
    arr=[j for j in read_jsonl(path) if j.get("instruction") and j.get("output")]
    # 补 task_type
    for j in arr: j["task_type"]=int(j.get("task_type",tt))
    arr=list({(j["instruction"],j["output"],j["task_type"]):j for j in arr}.values())
    if 0<k<len(arr): arr=random.sample(arr,k)
    return arr

def dump(path, rows):
    Path(OUT).mkdir(parents=True, exist_ok=True)
    with open(path,"w",encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--s0",type=int,default=8000)
    ap.add_argument("--s1",type=int,default=5000)
    ap.add_argument("--s2",type=int,default=5000)
    ap.add_argument("--s3",type=int,default=4000)
    ap.add_argument("--train_ratio",type=float,default=0.95)
    args=ap.parse_args()

    all=[]
    for tt,k in [(0,args.s0),(1,args.s1),(2,args.s2),(3,args.s3)]:
        part=load_cat(tt,k)
        print(f"✅ 类{tt}: {len(part)}")
        all.extend(part)

    random.shuffle(all)
    n=len(all); n_tr=int(n*args.train_ratio)
    train, val = all[:n_tr], all[n_tr:]
    dump(os.path.join(OUT,"train_all.jsonl"), train)
    dump(os.path.join(OUT,"val_all.jsonl"), val)
    print(f"🎯 总计 {n} → 训练 {len(train)} / 验证 {len(val)}")

if __name__=="__main__":
    main()
