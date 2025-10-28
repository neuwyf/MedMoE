#!/bin/bash
echo "🚀 正在修复 MedMoE 环境 ..."

# 激活环境（根据你的 conda 环境名称修改）
source ~/anaconda3/bin/activate mdemoe

echo "📦 卸载旧版本包..."
pip uninstall -y accelerate transformers peft bitsandbytes sentence-transformers numpy

echo "🔧 安装兼容版本..."
pip install numpy==1.26.4 --force-reinstall
pip install transformers==4.44.2 accelerate==1.2.1 peft==0.11.1 bitsandbytes==0.42.0 sentence-transformers==3.0.1 -U

echo "🧠 验证导入..."
python - <<'PYCODE'
import numpy, torch, transformers, accelerate, peft
print("✅ 导入成功！当前环境版本：")
print("numpy:", numpy.__version__)
print("transformers:", transformers.__version__)
print("accelerate:", accelerate.__version__)
print("peft:", peft.__version__)
print("torch:", torch.__version__)
PYCODE

echo "✅ 环境修复完成，可以重新运行训练："
echo "python src/train/train_medmoe.py --base_model baichuan-inc/Baichuan2-7B-Base --train_jsonl data/processed/train_all.jsonl --val_jsonl data/processed/val_all.jsonl --num_experts 4 --lora_rank 8 --lb_coef 0.1 --epochs 200 --batch_size 1 --grad_accum 16 --lr 5e-5 --max_len 1024 --early_stopping_patience 10"
