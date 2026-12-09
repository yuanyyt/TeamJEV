from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DecisionOutput:
    logits: torch.Tensor
    probs: torch.Tensor
    log_probs: torch.Tensor


class SetAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int = 512,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim 必须能被 num_heads 整除")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(dim)
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.o_proj = nn.Linear(dim, dim, bias=True)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn_in = nn.Linear(dim, ffn_dim, bias=True)
        self.ffn_out = nn.Linear(ffn_dim, dim, bias=True)

    def forward(self, x: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, K, D], option_mask: [B, K] (bool)
        batch_size, num_options, _ = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(batch_size, num_options, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(batch_size, num_options, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(batch_size, num_options, self.num_heads, self.head_dim).transpose(1, 2)

        # 有效行仅 attend 有效列；padding 行允许 attend 自身以避免全 -inf softmax 产生 NaN
        key_valid = option_mask[:, None, None, :]
        diag = torch.eye(num_options, dtype=torch.bool, device=x.device)[None, None, :, :]
        query_pad = (~option_mask)[:, None, :, None]
        attn_mask = key_valid | (query_pad & diag)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, num_options, self.dim)
        x = x + self.o_proj(attn_out)

        ffn_h = self.ffn_out(F.gelu(self.ffn_in(self.norm2(x))))
        x = x + ffn_h
        return x * option_mask.unsqueeze(-1).to(x.dtype)


class LightDecisionHead(nn.Module):
    def __init__(
        self,
        hidden_size: int = 2560,
        decision_dim: int = 512,
        num_blocks: int = 2,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.decision_dim = decision_dim
        self.scale = 1.0 / math.sqrt(decision_dim)

        self.query_proj = nn.Linear(hidden_size, decision_dim, bias=True)
        self.option_proj = nn.Linear(hidden_size, decision_dim, bias=True)
        self.blocks = nn.ModuleList([
            SetAttentionBlock(dim=decision_dim, num_heads=num_heads, ffn_dim=ffn_dim, dropout=dropout)
            for _ in range(num_blocks)
        ])
        self.readout_q = nn.Linear(decision_dim, decision_dim, bias=False)
        self.readout_e = nn.Linear(decision_dim, decision_dim, bias=False)

    def forward(
        self,
        query_hidden: torch.Tensor,
        option_hidden: torch.Tensor,
        option_mask: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> DecisionOutput:
        # 决策头在 FP32 上计算，接收 BF16/FP32 基座隐状态
        if query_hidden.ndim != 2 or option_hidden.ndim != 3:
            raise ValueError("query_hidden 需为 [B, H]，option_hidden 需为 [B, K, H]")
        batch_size, num_options, _ = option_hidden.shape
        if query_hidden.shape[0] != batch_size:
            raise ValueError("query_hidden 与 option_hidden 的 batch 维度不一致")

        if option_mask is None:
            option_mask = torch.ones((batch_size, num_options), dtype=torch.bool, device=option_hidden.device)
        else:
            option_mask = option_mask.to(dtype=torch.bool, device=option_hidden.device)
        if not torch.all(option_mask.any(dim=-1)):
            raise ValueError("每条决策至少需要一个有效选项")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature 必须为有限的正数")

        with torch.autocast(device_type=query_hidden.device.type, enabled=False):
            hq = query_hidden.to(dtype=torch.float32)
            ho = option_hidden.to(dtype=torch.float32)

            q = self.query_proj(hq)
            z = self.option_proj(ho) + q.unsqueeze(1)
            z = z * option_mask.unsqueeze(-1).to(z.dtype)

            for block in self.blocks:
                z = block(z, option_mask)

            uq = self.readout_q(q)
            ue = self.readout_e(z)
            logits = torch.einsum("bd,bkd->bk", uq, ue) * self.scale
            if not torch.isfinite(logits[option_mask]).all():
                raise ValueError("有效选项的决策分数必须为有限值")
            logits = logits.masked_fill(~option_mask, float("-inf"))
            scaled_logits = logits / temperature
            if not torch.isfinite(scaled_logits[option_mask]).all():
                raise ValueError("温度缩放后的有效选项分数必须为有限值")
            log_probs = F.log_softmax(scaled_logits, dim=-1)
            probs = log_probs.exp()
        return DecisionOutput(logits=logits, probs=probs, log_probs=log_probs)
