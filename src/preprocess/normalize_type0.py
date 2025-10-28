"""
仅规范化 0 类（医学问答）为统一 jsonl：{"instruction","input","output","task_type":0}
输入：data/raw/Chinese-medical-QA.(json|jsonl|csv) / chinese_medical_qa.(json|jsonl|csv)
输出：data/raw/chinese_medical_qa.jsonl
"""
import os, json
from pathlib import Path
import pandas as pd

RAW_DIR = "../../data/raw"
OUT = os.path.join(RAW_DIR, "chinese_medical_qa.jsonl")
CANDS = [
    "Chinese-medical-QA.jsonl","Chinese-medical-QA.json","Chinese-medical-QA.csv",
    "chinese_medical_qa.jsonl","chinese_medical_qa.json","chinese_medical_qa.csv"
]

def it_jsonl(p):
    with open(p,"r",encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line:
                yield json.loads(line)

def it_json(p):
    obj=json.load(open(p,"r",encoding="utf-8"))
    if isinstance(obj,list):
        for x in obj: yield x
    elif isinstance(obj,dict) and "data" in obj and isinstance(obj["data"],list):
        for x in obj["data"]: yield x
    else:
        yield obj

def it_csv(p):
    df=pd.read_csv(p)
    for _,r in df.iterrows():
        row={c:("" if pd.isna(r[c]) else str(r[c])) for c in df.columns}
        yield row

def main():
    src=None
    for fn in CANDS:
        p=os.path.join(RAW_DIR,fn)
        if os.path.isfile(p):
            src=p; break
    if not src:
        raise FileNotFoundError("未在 data/raw 找到 Chinese-medical-QA.(json|jsonl|csv)")

    ext=os.path.splitext(src)[1].lower()
    if ext==".jsonl": it=it_jsonl(src)
    elif ext==".json": it=it_json(src)
    else: it=it_csv(src)

    Path(RAW_DIR).mkdir(parents=True, exist_ok=True)
    cnt_in=cnt_out=0
    with open(OUT,"w",encoding="utf-8") as w:
        for rec in it:
            cnt_in+=1
            ins=str(rec.get("instruction",rec.get("question",""))).strip()
            outp=str(rec.get("output",rec.get("answer",""))).strip()
            if not ins or not outp: continue
            j={"instruction":ins,"input":"","output":outp,"task_type":0}
            w.write(json.dumps(j,ensure_ascii=False)+"\n"); cnt_out+=1
    print(f"✅ 规范化完成：读 {cnt_in} → 写 {cnt_out} 条 → {OUT}")

if __name__=="__main__":
    main()
