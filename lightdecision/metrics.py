from __future__ import annotations

import math

import torch

from lightdecision.losses import normalize_target_masses


def compute_ece(
    confidences: torch.Tensor,
    accuracies: torch.Tensor,
    num_bins: int = 10,
) -> float:
    if num_bins < 1:
        raise ValueError("num_bins 必须为正整数")
    conf = confidences.detach().to(dtype=torch.float32).reshape(-1)
    acc = accuracies.detach().to(dtype=torch.float32).reshape(-1)
    if conf.numel() == 0 or conf.shape != acc.shape:
        raise ValueError("confidences 与 accuracies 必须非空且形状一致")
    if not torch.isfinite(conf).all() or not torch.isfinite(acc).all():
        raise ValueError("confidences 与 accuracies 必须为有限值")

    boundaries = torch.linspace(0.0, 1.0, steps=num_bins + 1, device=conf.device)
    ece = torch.tensor(0.0, dtype=torch.float32, device=conf.device)
    total = float(conf.numel())
    for bin_idx in range(num_bins):
        low = boundaries[bin_idx]
        high = boundaries[bin_idx + 1]
        if bin_idx == 0:
            in_bin = (conf >= low) & (conf <= high)
        else:
            in_bin = (conf > low) & (conf <= high)
        count = int(in_bin.sum().item())
        if count == 0:
            continue
        avg_conf = conf[in_bin].mean()
        avg_acc = acc[in_bin].mean()
        ece = ece + (count / total) * torch.abs(avg_acc - avg_conf)
    return float(ece.item())


@torch.no_grad()
def _per_decision_stats(
    probs: torch.Tensor,
    log_probs: torch.Tensor,
    target_probs: torch.Tensor,
    option_mask: torch.Tensor,
    *,
    ref_probs: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> dict[str, torch.Tensor]:
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps 必须是有限的正数")
    mask = option_mask.detach().to(dtype=torch.bool, device=probs.device)
    if probs.shape != mask.shape or log_probs.shape != mask.shape or target_probs.shape != mask.shape:
        raise ValueError("probs、log_probs、target_probs 与 option_mask 的形状必须一致")
    if not torch.all(mask.any(dim=-1)):
        raise ValueError("每条决策至少需要一个有效选项")

    mask_f = mask.to(dtype=torch.float32)
    p = torch.where(mask, probs.detach().to(dtype=torch.float32), 0.0)
    lp = torch.where(mask, log_probs.detach().to(dtype=torch.float32), 0.0)
    if not torch.isfinite(p).all() or not torch.isfinite(lp).all():
        raise ValueError("有效选项的预测概率与对数概率必须为有限值")
    r = normalize_target_masses(target_probs.detach(), mask)

    nll = -(r * lp).sum(dim=-1)
    brier_score = (((p - r) ** 2) * mask_f).sum(dim=-1)
    expected_match_rate = (p * r).sum(dim=-1)
    entropy = -(p * lp).sum(dim=-1)

    masked_p = torch.where(mask, p, torch.full_like(p, -1.0))
    max_prob, pred_idx = masked_p.max(dim=-1)

    masked_r = torch.where(mask, r, torch.full_like(r, -1.0))
    max_target = masked_r.max(dim=-1).values
    chosen_target = torch.gather(r, dim=-1, index=pred_idx.unsqueeze(-1)).squeeze(-1)
    top1_acc = (chosen_target >= (max_target - 1e-7)).to(dtype=torch.float32)

    stats: dict[str, torch.Tensor] = {
        "nll": nll,
        "brier_score": brier_score,
        "top1_acc": top1_acc,
        "top1_target_mass": chosen_target,
        "expected_match_rate": expected_match_rate,
        "entropy": entropy,
        "max_prob": max_prob,
        "valid_options": mask_f.sum(dim=-1),
    }

    if ref_probs is not None:
        if ref_probs.shape != mask.shape:
            raise ValueError("ref_probs 与 option_mask 的形状必须一致")
        ref_p = torch.where(mask, ref_probs.detach().to(dtype=torch.float32), 0.0)
        if not torch.isfinite(ref_p).all():
            raise ValueError("有效选项的参考概率必须为有限值")
        ref_lp = torch.where(mask, torch.log(ref_p.clamp_min(eps)), torch.zeros_like(p))
        stats["kl_to_ref"] = (p * (lp - ref_lp) * mask_f).sum(dim=-1)
        stats["tv_to_ref"] = 0.5 * (torch.abs(p - ref_p) * mask_f).sum(dim=-1)

    return stats


@torch.no_grad()
def compute_decision_metrics(
    probs: torch.Tensor,
    log_probs: torch.Tensor,
    target_probs: torch.Tensor,
    option_mask: torch.Tensor,
    *,
    ref_probs: torch.Tensor | None = None,
    num_ece_bins: int = 10,
    eps: float = 1e-12,
) -> dict[str, float]:
    stats = _per_decision_stats(
        probs,
        log_probs,
        target_probs,
        option_mask,
        ref_probs=ref_probs,
        eps=eps,
    )
    metrics = {
        "nll": float(stats["nll"].mean().item()),
        "brier_score": float(stats["brier_score"].mean().item()),
        "top1_acc": float(stats["top1_acc"].mean().item()),
        "top1_target_mass": float(stats["top1_target_mass"].mean().item()),
        "expected_match_rate": float(stats["expected_match_rate"].mean().item()),
        "entropy": float(stats["entropy"].mean().item()),
        "max_prob": float(stats["max_prob"].mean().item()),
        "ece": compute_ece(stats["max_prob"], stats["top1_acc"], num_bins=num_ece_bins),
        "mean_valid_options": float(stats["valid_options"].mean().item()),
    }
    if "kl_to_ref" in stats:
        metrics["kl_to_ref"] = float(stats["kl_to_ref"].mean().item())
        metrics["tv_to_ref"] = float(stats["tv_to_ref"].mean().item())
    return metrics


class DecisionMetricAccumulator:
    def __init__(self, num_ece_bins: int = 10, eps: float = 1e-12) -> None:
        if num_ece_bins < 1:
            raise ValueError("num_ece_bins 必须为正整数")
        self.num_ece_bins = num_ece_bins
        self.eps = eps
        self._sums: dict[str, float] = {}
        self._confidences: list[torch.Tensor] = []
        self._accuracies: list[torch.Tensor] = []
        self._count = 0

    @torch.no_grad()
    def update(
        self,
        probs: torch.Tensor,
        log_probs: torch.Tensor,
        target_probs: torch.Tensor,
        option_mask: torch.Tensor,
        *,
        ref_probs: torch.Tensor | None = None,
    ) -> None:
        stats = _per_decision_stats(
            probs,
            log_probs,
            target_probs,
            option_mask,
            ref_probs=ref_probs,
            eps=self.eps,
        )
        batch_size = int(stats["nll"].numel())
        self._count += batch_size
        for key, tensor in stats.items():
            self._sums[key] = self._sums.get(key, 0.0) + float(tensor.sum().item())
        self._confidences.append(stats["max_prob"].cpu())
        self._accuracies.append(stats["top1_acc"].cpu())

    def compute(self) -> dict[str, float]:
        if self._count == 0:
            raise ValueError("尚未累积任何决策样本，无法计算汇总指标")
        metrics = {
            "nll": self._sums["nll"] / self._count,
            "brier_score": self._sums["brier_score"] / self._count,
            "top1_acc": self._sums["top1_acc"] / self._count,
            "top1_target_mass": self._sums["top1_target_mass"] / self._count,
            "expected_match_rate": self._sums["expected_match_rate"] / self._count,
            "entropy": self._sums["entropy"] / self._count,
            "max_prob": self._sums["max_prob"] / self._count,
            "ece": compute_ece(
                torch.cat(self._confidences, dim=0),
                torch.cat(self._accuracies, dim=0),
                num_bins=self.num_ece_bins,
            ),
            "mean_valid_options": self._sums["valid_options"] / self._count,
        }
        if "kl_to_ref" in self._sums:
            metrics["kl_to_ref"] = self._sums["kl_to_ref"] / self._count
            metrics["tv_to_ref"] = self._sums["tv_to_ref"] / self._count
        return metrics
