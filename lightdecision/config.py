from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class LightDecisionConfig:
    backbone_model_name: str = "Qwen/Qwen3.5-4B"
    backbone_hidden_size: int = 2560
    decision_dim: int = 512
    num_set_blocks: int = 2
    num_attention_heads: int = 8
    ffn_hidden_size: int = 2048
    dropout: float = 0.0
    temperature: float = 1.0
    freeze_vision: bool = True
    sft_backbone_lr: float = 4e-6
    sft_head_lr: float = 4e-5
    rlcd_backbone_lr: float = 7.5e-7
    rlcd_head_lr: float = 7.5e-6
    rlcd_alpha: float = 0.5
    rlcd_beta: float = 0.01
    rlcd_epsilon: float = 0.1
    rlcd_num_draws: int = 16

    def __post_init__(self) -> None:
        if self.backbone_hidden_size <= 0 or self.decision_dim <= 0:
            raise ValueError("hidden_size 与 decision_dim 必须为正整数")
        if self.num_set_blocks < 1 or self.num_attention_heads < 1:
            raise ValueError("num_set_blocks 与 num_attention_heads 必须为正整数")
        if self.decision_dim % self.num_attention_heads != 0:
            raise ValueError("decision_dim 必须能被 num_attention_heads 整除")
        if self.ffn_hidden_size <= 0:
            raise ValueError("ffn_hidden_size 必须为正整数")
        if isinstance(self.temperature, bool) or not isinstance(self.temperature, (int, float)) or not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature 必须为有限的正数")
