from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import Qwen3_5Model
from transformers.cache_utils import Cache

from lightdecision.config import LightDecisionConfig
from lightdecision.head import DecisionOutput, LightDecisionHead


def _extract_backbone_hidden_size(backbone: Qwen3_5Model) -> int:
    text_cfg = getattr(backbone.config, "text_config", backbone.config)
    return int(text_cfg.hidden_size)


def _clone_and_repeat_cache(cache: Cache, repeats: int) -> Cache:
    cloned = copy.copy(cache)
    new_layers = []
    for layer in cache.layers:
        layer_copy = copy.copy(layer)
        if getattr(layer_copy, "keys", None) is not None:
            layer_copy.keys = layer_copy.keys.repeat_interleave(repeats, dim=0).contiguous()
        if getattr(layer_copy, "values", None) is not None:
            layer_copy.values = layer_copy.values.repeat_interleave(repeats, dim=0).contiguous()
        if getattr(layer_copy, "conv_states", None) is not None:
            layer_copy.conv_states = layer_copy.conv_states.repeat_interleave(repeats, dim=0).contiguous()
            layer_copy.max_batch_size = layer_copy.conv_states.shape[0]
        if getattr(layer_copy, "recurrent_states", None) is not None:
            layer_copy.recurrent_states = layer_copy.recurrent_states.repeat_interleave(repeats, dim=0).contiguous()
        new_layers.append(layer_copy)
    cloned.layers = new_layers
    return cloned


def _last_valid_hidden(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    # 提取每个序列最后一个有效 token 的隐状态，兼容右侧 padding
    lengths = attention_mask.to(dtype=torch.long).sum(dim=-1)
    if torch.any(lengths <= 0):
        raise ValueError("序列有效长度必须大于零")
    last_pos = lengths - 1
    batch_indices = torch.arange(hidden_states.size(0), device=hidden_states.device)
    return hidden_states[batch_indices, last_pos]


def _infer_mm_token_type_ids(
    input_ids: torch.LongTensor,
    config: Any,
) -> torch.IntTensor:
    mm_types = torch.zeros_like(input_ids, dtype=torch.int32)
    image_token_id = getattr(config, "image_token_id", None)
    video_token_id = getattr(config, "video_token_id", None)
    if image_token_id is not None:
        mm_types = mm_types.masked_fill(input_ids == image_token_id, 1)
    if video_token_id is not None:
        mm_types = mm_types.masked_fill(input_ids == video_token_id, 2)
    return mm_types


class LightDecisionModel(nn.Module):
    def __init__(
        self,
        backbone: Qwen3_5Model,
        config: LightDecisionConfig | None = None,
    ) -> None:
        super().__init__()
        hidden_size = _extract_backbone_hidden_size(backbone)
        if config is None:
            config = LightDecisionConfig(backbone_hidden_size=hidden_size)
        elif config.backbone_hidden_size != hidden_size:
            config = copy.replace(config, backbone_hidden_size=hidden_size)

        self.config = config
        self.backbone = backbone
        self.decision_head = LightDecisionHead(
            hidden_size=config.backbone_hidden_size,
            decision_dim=config.decision_dim,
            num_blocks=config.num_set_blocks,
            num_heads=config.num_attention_heads,
            ffn_dim=config.ffn_hidden_size,
            dropout=config.dropout,
        )
        if config.freeze_vision:
            self.freeze_vision_modules()

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str | Path = "Qwen/Qwen3.5-4B",
        config: LightDecisionConfig | None = None,
        torch_dtype: torch.dtype = torch.bfloat16,
        **kwargs: Any,
    ) -> LightDecisionModel:
        backbone = Qwen3_5Model.from_pretrained(
            str(model_name_or_path),
            dtype=torch_dtype,
            **kwargs,
        )
        model_config = config or LightDecisionConfig(backbone_model_name=str(model_name_or_path))
        return cls(backbone=backbone, config=model_config)

    @classmethod
    def from_backbone(
        cls,
        backbone: Qwen3_5Model,
        config: LightDecisionConfig | None = None,
    ) -> LightDecisionModel:
        return cls(backbone=backbone, config=config)

    def freeze_vision_modules(self) -> None:
        visual = getattr(self.backbone, "visual", None)
        if visual is not None:
            for param in visual.parameters():
                param.requires_grad = False

    def parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.decision_head.parameters() if p.requires_grad]
        groups: list[dict[str, Any]] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr, "weight_decay": weight_decay})
        return groups

    def forward_branches(
        self,
        branch_input_ids: torch.LongTensor,
        branch_attention_mask: torch.Tensor,
        query_end_positions: torch.LongTensor,
        option_end_positions: torch.LongTensor,
        branch_to_decision: torch.LongTensor,
        num_decisions: int,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        temperature: float | None = None,
    ) -> tuple[DecisionOutput, torch.BoolTensor]:
        # 将不同长度的选项分支打包前向，随后按决策重组为 [B, K_max, H] 送入置换等变决策头
        if mm_token_type_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
            mm_token_type_ids = _infer_mm_token_type_ids(branch_input_ids, self.backbone.config)
        outputs = self.backbone(
            input_ids=branch_input_ids,
            attention_mask=branch_attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state
        total_branches = hidden.size(0)
        branch_indices = torch.arange(total_branches, device=hidden.device)
        branch_hq = hidden[branch_indices, query_end_positions]
        branch_ho = hidden[branch_indices, option_end_positions]

        grouped_ho: list[torch.Tensor] = []
        grouped_hq: list[torch.Tensor] = []
        counts: list[int] = []
        for decision_idx in range(num_decisions):
            selector = branch_to_decision == decision_idx
            if not torch.any(selector):
                raise ValueError(f"决策 {decision_idx} 缺少有效选项分支")
            dec_ho = branch_ho[selector]
            dec_hq = branch_hq[selector][0]
            grouped_ho.append(dec_ho)
            grouped_hq.append(dec_hq)
            counts.append(dec_ho.size(0))

        max_options = max(counts)
        hidden_size = hidden.size(-1)
        padded_ho = hidden.new_zeros((num_decisions, max_options, hidden_size))
        option_mask = torch.zeros((num_decisions, max_options), dtype=torch.bool, device=hidden.device)
        for idx, dec_ho in enumerate(grouped_ho):
            k_i = dec_ho.size(0)
            padded_ho[idx, :k_i] = dec_ho
            option_mask[idx, :k_i] = True

        stacked_hq = torch.stack(grouped_hq, dim=0)
        decision_out = self.decision_head(
            stacked_hq, padded_ho, option_mask=option_mask,
            temperature=self.config.temperature if temperature is None else temperature,
        )
        return decision_out, option_mask

    def forward_with_prefix_cache(
        self,
        prefix_input_ids: torch.LongTensor,
        option_input_ids: torch.LongTensor,
        prefix_attention_mask: torch.Tensor | None = None,
        option_attention_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.LongTensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.LongTensor | None = None,
        mm_token_type_ids: torch.IntTensor | None = None,
        option_chunk_size: int | None = None,
        temperature: float | None = None,
    ) -> DecisionOutput:
        # 论文 Section 3.4：单次预填充共享多模态前缀，随后复用前缀缓存并行评估全部 K 个选项后缀
        if prefix_input_ids.ndim != 2 or prefix_input_ids.size(0) != 1:
            raise ValueError("prefix_input_ids 必须为单条共享前缀 [1, L]")
        if option_input_ids.ndim != 2 or option_input_ids.size(0) < 1:
            raise ValueError("option_input_ids 必须为 [K, C] 且 K >= 1")

        device = prefix_input_ids.device
        prefix_len = prefix_input_ids.size(1)
        num_options = option_input_ids.size(0)

        if prefix_attention_mask is None:
            prefix_attention_mask = torch.ones((1, prefix_len), dtype=torch.long, device=device)
        if option_attention_mask is None:
            option_attention_mask = torch.ones_like(option_input_ids, dtype=torch.long)

        # 第一步：单次预填充共享前缀，缓存 Full-Attention KV、Gated DeltaNet 卷积/循环状态及位置偏移
        if mm_token_type_ids is None and (image_grid_thw is not None or video_grid_thw is not None):
            mm_token_type_ids = _infer_mm_token_type_ids(prefix_input_ids, self.backbone.config)
        prefix_out = self.backbone(
            input_ids=prefix_input_ids,
            attention_mask=prefix_attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            use_cache=True,
        )
        prefix_cache = prefix_out.past_key_values
        if prefix_cache is None:
            raise RuntimeError("backbone 未返回 past_key_values，无法执行前缀缓存复用")
        saved_rope_deltas = getattr(self.backbone, "rope_deltas", None)
        query_hidden = _last_valid_hidden(prefix_out.last_hidden_state, prefix_attention_mask)

        # 第二步：分块复制前缀缓存，并行逐 token 推进所有 K 条选项后缀（保证 Gated DeltaNet 严格复用前缀卷积/循环状态）
        chunk_size = num_options if option_chunk_size is None else max(1, int(option_chunk_size))
        option_hiddens: list[torch.Tensor] = []

        for start in range(0, num_options, chunk_size):
            end = min(start + chunk_size, num_options)
            chunk_k = end - start
            chunk_ids = option_input_ids[start:end]
            chunk_opt_mask = option_attention_mask[start:end]
            chunk_lengths = chunk_opt_mask.to(dtype=torch.long).sum(dim=-1)
            if torch.any(chunk_lengths <= 0):
                raise ValueError("选项后缀有效长度必须大于零")
            last_steps = chunk_lengths - 1
            max_steps = int(chunk_lengths.max().item())

            chunk_cache = _clone_and_repeat_cache(prefix_cache, chunk_k)
            if saved_rope_deltas is not None:
                self.backbone.rope_deltas = saved_rope_deltas.expand(chunk_k, -1).clone()

            prefix_mask_expanded = prefix_attention_mask.expand(chunk_k, -1)
            chunk_terminal: torch.Tensor | None = None
            for step in range(max_steps):
                step_ids = chunk_ids[:, step : step + 1]
                step_full_mask = torch.cat(
                    [prefix_mask_expanded, chunk_opt_mask[:, : step + 1]],
                    dim=1,
                )
                cache_pos = torch.tensor([prefix_len + step], dtype=torch.long, device=device)
                step_pos_1d = (step_full_mask.long().cumsum(-1)[:, -1:] - 1).clamp_min(0)
                if saved_rope_deltas is not None:
                    step_pos_1d = step_pos_1d + saved_rope_deltas.expand(chunk_k, -1).to(device=device)
                step_position_ids = step_pos_1d.unsqueeze(0).expand(3, -1, -1).contiguous()
                step_out = self.backbone(
                    input_ids=step_ids,
                    attention_mask=step_full_mask,
                    position_ids=step_position_ids,
                    past_key_values=chunk_cache,
                    cache_position=cache_pos,
                    use_cache=True,
                )
                step_hidden = step_out.last_hidden_state[:, 0, :]
                if chunk_terminal is None:
                    chunk_terminal = step_hidden.new_zeros((chunk_k, step_hidden.size(-1)))
                finished = last_steps == step
                if torch.any(finished):
                    chunk_terminal[finished] = step_hidden[finished]

            if chunk_terminal is None:
                raise RuntimeError("选项后缀编码未产生隐状态")
            option_hiddens.append(chunk_terminal)

        if saved_rope_deltas is not None:
            self.backbone.rope_deltas = saved_rope_deltas

        stacked_options = torch.cat(option_hiddens, dim=0).unsqueeze(0)
        option_mask = torch.ones((1, num_options), dtype=torch.bool, device=device)
        return self.decision_head(
            query_hidden, stacked_options, option_mask=option_mask,
            temperature=self.config.temperature if temperature is None else temperature,
        )
