from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path
from typing import Any, Mapping

import swanlab
import torch

from lightdecision.config import LightDecisionConfig
from lightdecision.metrics import compute_decision_metrics


SWANLAB_MODES = ("online", "local", "offline", "disabled")


def _to_float(value: float | int | torch.Tensor, name: str) -> float:
    scalar = float(value.detach().item()) if isinstance(value, torch.Tensor) else float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"上报指标 {name} 必须为有限值，实际为 {scalar}")
    return scalar


class SwanLabTracker:
    def __init__(
        self,
        *,
        project: str = "teamjev",
        experiment_name: str = "lightdecision-qwen3.5-4b",
        mode: str = "online",
        model_config: LightDecisionConfig | None = None,
        config: Mapping[str, Any] | None = None,
        log_dir: str | Path | None = None,
        tags: list[str] | None = None,
        description: str | None = None,
        num_ece_bins: int = 10,
        reinit: bool | None = None,
    ) -> None:
        if mode not in SWANLAB_MODES:
            raise ValueError(f"不支持的 SwanLab 模式: {mode}，可选值: {SWANLAB_MODES}")
        if num_ece_bins < 1:
            raise ValueError("num_ece_bins 必须为正整数")

        merged_config: dict[str, Any] = {}
        if model_config is not None:
            merged_config.update(asdict(model_config))
        if config is not None:
            merged_config.update(dict(config))

        init_kwargs: dict[str, Any] = {
            "project": project,
            "name": experiment_name,
            "mode": mode,
            "config": merged_config,
        }
        if log_dir is not None:
            init_kwargs["log_dir"] = str(log_dir)
        if tags is not None:
            init_kwargs["tags"] = tags
        if description is not None:
            init_kwargs["description"] = description
        if reinit is not None:
            init_kwargs["reinit"] = reinit

        self.mode = mode
        self.num_ece_bins = num_ece_bins
        self.run = swanlab.init(**init_kwargs)
        self._finished = False

    def __enter__(self) -> SwanLabTracker:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.finish()

    def _log_payload(self, payload: dict[str, float], step: int) -> dict[str, float]:
        if self._finished:
            raise RuntimeError("SwanLabTracker 已结束，无法继续上报指标")
        if step < 0:
            raise ValueError("step 不能为负数")
        self.run.log(payload, step=step)
        return payload

    def log_sft_step(
        self,
        step: int,
        *,
        loss: float | torch.Tensor,
        probs: torch.Tensor,
        log_probs: torch.Tensor,
        target_probs: torch.Tensor,
        option_mask: torch.Tensor,
        lr_backbone: float | None = None,
        lr_head: float | None = None,
        grad_norm: float | torch.Tensor | None = None,
        epoch: float | int | None = None,
        extra: Mapping[str, float | int | torch.Tensor] | None = None,
    ) -> dict[str, float]:
        decision_metrics = compute_decision_metrics(
            probs,
            log_probs,
            target_probs,
            option_mask,
            num_ece_bins=self.num_ece_bins,
        )
        payload: dict[str, float] = {"sft/loss": _to_float(loss, "sft/loss")}
        for key, value in decision_metrics.items():
            payload[f"sft/{key}"] = _to_float(value, f"sft/{key}")
        if lr_backbone is not None:
            payload["sft/lr_backbone"] = _to_float(lr_backbone, "sft/lr_backbone")
        if lr_head is not None:
            payload["sft/lr_head"] = _to_float(lr_head, "sft/lr_head")
        if grad_norm is not None:
            payload["sft/grad_norm"] = _to_float(grad_norm, "sft/grad_norm")
        if epoch is not None:
            payload["sft/epoch"] = _to_float(epoch, "sft/epoch")
        if extra is not None:
            for key, value in extra.items():
                payload[f"sft/{key}"] = _to_float(value, f"sft/{key}")
        return self._log_payload(payload, step=step)

    def log_rlcd_step(
        self,
        step: int,
        *,
        loss: float | torch.Tensor,
        probs: torch.Tensor,
        log_probs: torch.Tensor,
        ref_probs: torch.Tensor,
        target_probs: torch.Tensor,
        option_mask: torch.Tensor,
        rlcd_metrics: Mapping[str, float | int | torch.Tensor] | None = None,
        lr_backbone: float | None = None,
        lr_head: float | None = None,
        grad_norm: float | torch.Tensor | None = None,
        epoch: float | int | None = None,
        extra: Mapping[str, float | int | torch.Tensor] | None = None,
    ) -> dict[str, float]:
        decision_metrics = compute_decision_metrics(
            probs,
            log_probs,
            target_probs,
            option_mask,
            ref_probs=ref_probs,
            num_ece_bins=self.num_ece_bins,
        )
        payload: dict[str, float] = {"rlcd/loss": _to_float(loss, "rlcd/loss")}
        if rlcd_metrics is not None:
            for key, value in rlcd_metrics.items():
                if key == "loss":
                    continue
                payload[f"rlcd/{key}"] = _to_float(value, f"rlcd/{key}")
        for key, value in decision_metrics.items():
            payload[f"rlcd/{key}"] = _to_float(value, f"rlcd/{key}")
        if lr_backbone is not None:
            payload["rlcd/lr_backbone"] = _to_float(lr_backbone, "rlcd/lr_backbone")
        if lr_head is not None:
            payload["rlcd/lr_head"] = _to_float(lr_head, "rlcd/lr_head")
        if grad_norm is not None:
            payload["rlcd/grad_norm"] = _to_float(grad_norm, "rlcd/grad_norm")
        if epoch is not None:
            payload["rlcd/epoch"] = _to_float(epoch, "rlcd/epoch")
        if extra is not None:
            for key, value in extra.items():
                payload[f"rlcd/{key}"] = _to_float(value, f"rlcd/{key}")
        return self._log_payload(payload, step=step)

    def log_eval(
        self,
        step: int,
        *,
        split: str,
        metrics: Mapping[str, float | int | torch.Tensor],
        stage: str | None = None,
    ) -> dict[str, float]:
        if not split.strip():
            raise ValueError("split 不能为空")
        prefix = f"eval/{stage}/{split}" if stage else f"eval/{split}"
        payload = {f"{prefix}/{key}": _to_float(value, f"{prefix}/{key}") for key, value in metrics.items()}
        return self._log_payload(payload, step=step)

    def finish(self) -> None:
        if not self._finished:
            self.run.finish()
            self._finished = True
