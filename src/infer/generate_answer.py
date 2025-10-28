import argparse, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.models.lora_moe import apply_loramoe, get_activated_experts

def main():
    parser = argparse.ArgumentParser(description="Generate answer from LoRAMoE model.")
    parser.add_argument("--ckpt", type=str, default="models/medmoe")
    parser.add_argument("--num_experts", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--expert_names", type=str, default="医学专家,心理专家,营养专家,健康推荐专家")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--topk", type=int, default=2)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    expert_names = args.expert_names.split(",")

    tok = AutoTokenizer.from_pretrained(args.ckpt, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.ckpt, torch_dtype=torch.float16, device_map="auto")
    model = apply_loramoe(model, ("q_proj", "v_proj"), rank=args.lora_rank, num_experts=args.num_experts)

    prompt = f"用户：{args.query}\n助手："
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=0.9)
    text = tok.decode(out[0], skip_special_tokens=True)
    reply = text.split("助手：", 1)[-1].strip()

    moe_blocks = getattr(model, "_moe_blocks", [])
    route_info = get_activated_experts(moe_blocks, expert_names=expert_names, topk=args.topk)

    print(f"答：{reply}\n")
    if route_info:
        print("→ 激活专家（按层统计，topk）:")
        for r in route_info[:3]:
            names = " / ".join([f"{n}({w:.3f})" for n, w in zip(r["top_names"], r["weights"])])
            print(f"  - layer#{r['layer_idx']}: {names}")

if __name__ == "__main__":
    main()
