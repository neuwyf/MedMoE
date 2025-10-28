"""
轻量级 LoRAMoE 实现（独立、可直接注入 HF 模型的线性层）
- 在 q_proj / v_proj 上旁路注入 Router + N 个 LoRA 专家
- 训练时支持 Load Balancing Loss（防止路由塌陷）
- 推理时可读取“激活专家”用于可解释输出
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Iterable, List, Optional

class LoRAAdapter(nn.Module):
    def __init__(self, hidden_dim: int, rank: int = 8, alpha: int = 32):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.down = nn.Linear(hidden_dim, rank, bias=False)
        self.up = nn.Linear(rank, hidden_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.down.weight, a=5 ** 0.5)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x)) * self.scale


class LoRAMoEBlock(nn.Module):
    """
    一个注入到线性层上的“旁路”模块：y = Linear(x) + MoE(x)
    - router: 产生每个专家的 soft 权重
    - experts: 多个 LoRAAdapter
    - forward 时会保存本 batch 的 router 权重，供训练的负载均衡与推理解释使用
    """
    def __init__(self, hidden_dim: int, rank: int = 8, num_experts: int = 4):
        super().__init__()
        self.num_experts = int(num_experts)
        self.router = nn.Linear(hidden_dim, self.num_experts)
        self.experts = nn.ModuleList([LoRAAdapter(hidden_dim, rank) for _ in range(self.num_experts)])
        # 供训练/推理查询
        self.last_weights: Optional[torch.Tensor] = None  # [B, E]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, S, H] 或 [B, H]
        if x.dim() == 3:
            pooled = x.mean(dim=1)   # [B, H]
        else:
            pooled = x               # [B, H]

        weights = F.softmax(self.router(pooled), dim=-1)  # [B, E]
        self.last_weights = weights  # 保存本 batch 的路由分布（最后一次 forward 会覆盖）

        # 专家加权输出
        y = 0
        for i, expert in enumerate(self.experts):
            e_out = expert(x)
            if x.dim() == 3:
                w = weights[:, i].view(-1, 1, 1)
            else:
                w = weights[:, i].view(-1, 1)
            y = y + e_out * w
        return y


def apply_loramoe(model: nn.Module,
                  target_module_names: Iterable[str] = ("q_proj", "v_proj"),
                  rank: int = 8,
                  num_experts: int = 4) -> nn.Module:
    """
    给指定 Linear 层注入 LoRAMoE：原 forward(x) -> forward(x) + MoE(x)
    同时在 model 上挂载 _moe_blocks 便于训练时收集路由、计算平衡损失
    """
    if not hasattr(model, "_moe_blocks"):
        model._moe_blocks: List[LoRAMoEBlock] = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(t in name for t in target_module_names):
            hidden = module.out_features
            moe = LoRAMoEBlock(hidden, rank=rank, num_experts=num_experts)
            orig_forward = module.forward

            def wrapped(x, _m=module, _moe=moe):
                return orig_forward(x) + _moe(x)

            module.forward = wrapped  # monkey-patch
            model._moe_blocks.append(moe)
            print(f"✅ 注入 LoRAMoE 到层: {name} (H={hidden}, rank={rank}, experts={num_experts})")

    if len(model._moe_blocks) == 0:
        print("⚠️ 未找到可注入的目标层（请确认 target_module_names 与模型层名匹配）")
    return model


def compute_load_balancing_loss(moe_blocks: List[LoRAMoEBlock], lb_coef: float = 0.1) -> torch.Tensor:
    """
    负载均衡损失：鼓励所有专家使用分布接近均匀
    L = mean_i [(mean_b w_{b,i} - 1/E)^2]
    """
    if not moe_blocks:
        return torch.zeros((), dtype=torch.float32, device="cpu")

    losses = []
    for blk in moe_blocks:
        if blk.last_weights is None:
            continue
        # [B, E] -> [E]
        probs_mean = blk.last_weights.mean(dim=0)
        uniform = torch.full_like(probs_mean, 1.0 / blk.num_experts)
        losses.append(((probs_mean - uniform) ** 2).mean())

    if not losses:
        return torch.zeros((), dtype=torch.float32, device="cpu")

    loss = torch.stack(losses).mean() * lb_coef
    return loss


def get_activated_experts(moe_blocks: List[LoRAMoEBlock], expert_names: Optional[List[str]] = None, topk: int = 1):
    """
    从最近一次前向保存的权重中，导出激活专家（可解释）
    返回形如：{"layer_idx": int, "top_indices": [..], "top_names": [..], "weights": [..]}
    """
    results = []
    if expert_names is not None:
        assert all(isinstance(s, str) for s in expert_names), "expert_names 必须是字符串列表"

    for li, blk in enumerate(moe_blocks):
        if blk.last_weights is None:
            continue
        # 取 batch 内平均权重，求 topk
        mean_w = blk.last_weights.mean(dim=0)  # [E]
        vals, idxs = torch.topk(mean_w, k=min(topk, blk.num_experts))
        idxs_list = idxs.tolist()
        names = [expert_names[i] for i in idxs_list] if expert_names else None
        results.append({
            "layer_idx": li,
            "top_indices": idxs_list,
            "top_names": names,
            "weights": vals.tolist(),
        })
    return results
