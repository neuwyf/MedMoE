import os, json, argparse
from dataclasses import dataclass
import torch
from torch import nn
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
)
from src.models.lora_moe import apply_loramoe, compute_load_balancing_loss
from torch.utils.tensorboard import SummaryWriter
from modelscope import snapshot_download

# =====================================================
# 1️⃣ 获取 MiniCPM-2B 模型（优先 ModelScope 国内源）
# =====================================================
def get_minicpm_model():
    try:
        model_dir = snapshot_download(
            'OpenBMB/MiniCPM-2B-sft-fp32',   # 模型名称
            cache_dir='./data/modelscope',   # 模型缓存目录
            revision='master'
        )
        print(f"✅ 模型已下载或已存在于缓存：{model_dir}")
        return model_dir
    except Exception as e:
        print("❌ ModelScope 下载失败，将尝试使用本地缓存路径")
        local_dir = './data/modelscope/OpenBMB/MiniCPM-2B-sft-fp32'
        if os.path.exists(local_dir):
            print(f"✅ 使用本地缓存模型：{local_dir}")
            return local_dir
        else:
            raise RuntimeError(f"❌ 无法加载 MiniCPM-2B 模型，请检查网络或手动下载：{e}")


# =====================================================
# 2️⃣ 数据集定义
# =====================================================
class JsonlSFTDataset(Dataset):
    def __init__(self, path, tok, max_len=1024):
        self.items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                j = json.loads(line)
                ins = j.get("instruction", "").strip()
                inp = j.get("input", "").strip()
                out = j.get("output", "").strip()
                if not ins or not out:
                    continue
                prompt = ins if not inp else f"{ins}\n{inp}"
                text = f"用户：{prompt}\n助手：{out}"
                self.items.append(text)
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        enc = self.tok(self.items[i], truncation=True, max_length=self.max_len, return_tensors="pt")
        ids = enc["input_ids"][0]
        att = enc["attention_mask"][0]
        return {"input_ids": ids, "attention_mask": att, "labels": ids.clone()}


@dataclass
class Collator:
    tok: AutoTokenizer
    def __call__(self, feats):
        return self.tok.pad(feats, padding=True, return_tensors="pt")


# =====================================================
# 3️⃣ 模型封装：主任务损失 + 负载均衡损失
# =====================================================
class ModelWithBalance(nn.Module):
    def __init__(self, base_model: nn.Module, lb_coef: float = 0.1):
        super().__init__()
        self.base = base_model
        self.lb_coef = lb_coef
        self.last_lb_loss = 0.0

    def forward(self, **batch):
        outputs = self.base(**batch)
        loss = getattr(outputs, "loss", None)
        moe_blocks = getattr(self.base, "_moe_blocks", [])
        lb_loss = compute_load_balancing_loss(moe_blocks, lb_coef=self.lb_coef).to(outputs.logits.device)
        self.last_lb_loss = float(lb_loss.detach().cpu())
        outputs.loss = loss + lb_loss if loss is not None else lb_loss
        return outputs


# =====================================================
# 4️⃣ TensorBoard 可视化
# =====================================================
class TensorboardCallback:
    def __init__(self, model):
        self.model = model
        self.writer = SummaryWriter(log_dir="logs")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        step = state.global_step
        if "loss" in logs:
            self.writer.add_scalar("train/loss", logs["loss"], step)
        if "eval_loss" in logs:
            self.writer.add_scalar("eval/loss", logs["eval_loss"], step)
        self.writer.add_scalar("train/lb_loss", self.model.last_lb_loss, step)

    def on_train_end(self, *_, **__):
        self.writer.close()


# =====================================================
# 5️⃣ 主训练函数
# =====================================================
def main():
    parser = argparse.ArgumentParser(description="Train LoRAMoE model with MiniCPM-2B backbone.")
    parser.add_argument("--train_jsonl", type=str, default="../../data/processed/train_all.jsonl")
    parser.add_argument("--val_jsonl", type=str, default="../../data/processed/val_all.jsonl")
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lb_coef", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max_len", type=int, default=1024)
    parser.add_argument("--early_stopping_patience", type=int, default=10)
    args = parser.parse_args()

    print("🧩 Training configuration:", vars(args))

    # ---------- 加载 MiniCPM 模型 ----------
    model_dir = get_minicpm_model()
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True
    )

    base = apply_loramoe(base, ("q_proj", "v_proj"), rank=args.lora_rank, num_experts=args.num_experts)
    model = ModelWithBalance(base, lb_coef=args.lb_coef)

    # ---------- 加载数据 ----------
    train_ds = JsonlSFTDataset(args.train_jsonl, tok, max_len=args.max_len)
    val_ds = JsonlSFTDataset(args.val_jsonl, tok, max_len=args.max_len)
    col = Collator(tok)

    # ---------- 训练参数 ----------
    train_args = TrainingArguments(
        output_dir="models/minicpm_moe",
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        logging_steps=50,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="tensorboard",
        fp16=True,
        gradient_checkpointing=True,
        dataloader_num_workers=4,
        optim="adamw_torch",
        logging_dir="logs",
    )

    # ---------- Trainer ----------
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=col,
        tokenizer=tok,
        callbacks=[
            TensorboardCallback(model),
            EarlyStoppingCallback(early_stopping_patience=args.early_stopping_patience)
        ]
    )

    # ---------- 开始训练 ----------
    trainer.train()
    trainer.save_model("models/minicpm_moe")
    tok.save_pretrained("models/minicpm_moe")
    print("✅ Training finished. Best model saved at models/minicpm_moe")


if __name__ == "__main__":
    main()
