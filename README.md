# MedMoE 最小可运行包（本地数据 → 训练 → 推理）

## 目录
- src/models/lora_moe.py               # 轻量 LoRAMoE（可直接注入）
- src/preprocess/normalize_type0.py    # 将 Chinese-medical-QA 规范化为 jsonl (task_type=0)
- src/preprocess/extract_all_experts_local.py  # 多类本地合并器（等你补齐 1/2/3 再用）
- src/train/train_medmoe.py            # HF Trainer 训练脚本（不依赖外部 LoRAMoE 仓库）
- src/infer/generate_answer.py         # 本地推理测试
- src/server/api.py                    # FastAPI 简易接口

## 使用
1) 准备数据
   - 将原始 0 类文件放到 data/raw/（支持 Chinese-medical-QA.json/jsonl/csv）
   - 运行：`python src/preprocess/normalize_type0.py` 生成 data/raw/chinese_medical_qa.jsonl

2) 划分（可选）：
   - 使用你已有的 sample/划分脚本生成 data/processed/train_type0.jsonl & val_type0.jsonl
     或者直接把 chinese_medical_qa.jsonl 拷贝到 processed 并手工切分。

3) 训练（当前仅 0 类）
   ```bash
   pip install transformers accelerate bitsandbytes pandas
   export BASE_MODEL="baichuan-inc/Baichuan2-7B-Base"
   python src/train/train_medmoe.py
   ```

4) 推理
   ```bash
   python src/infer/generate_answer.py
   ```

5) 补齐 1/2/3 类后，使用：
   ```bash
   python src/preprocess/extract_all_experts_local.py --s0 8000 --s1 5000 --s2 5000 --s3 4000 --train_ratio 0.95
   export TRAIN_JSONL=data/processed/train_all.jsonl
   export VAL_JSONL=data/processed/val_all.jsonl
   python src/train/train_medmoe.py
   ```
