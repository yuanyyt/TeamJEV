from __future__ import annotations

import math

import torch


def normalize_target_masses(masses: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
    option_mask = option_mask.to(dtype=torch.bool, device=masses.device)
    if masses.shape != option_mask.shape:
        raise ValueError("监督质量与选项掩码的形状必须一致")
    masked = torch.where(option_mask, masses.to(dtype=torch.float32), 0.0)
    if not torch.isfinite(masked).all():
        raise ValueError("有效选项的监督质量必须为有限值")
    if torch.any(masked < 0):
        raise ValueError("监督质量不能为负数")
    totals = masked.sum(dim=-1, keepdim=True)
    if torch.any(totals <= 0):
        raise ValueError("每条决策的有效监督质量之和必须为正数")
    return masked / totals


def _validated_log_probs(log_probs: torch.Tensor, option_mask: torch.Tensor) -> torch.Tensor:
    if log_probs.shape != option_mask.shape:
        raise ValueError("对数概率与选项掩码的形状必须一致")
    safe_log_probs = torch.where(option_mask, log_probs.to(torch.float32), 0.0)
    if not torch.isfinite(safe_log_probs).all():
        raise ValueError("有效选项的对数概率必须为有限值")
    return safe_log_probs


def _validated_probs(probs: torch.Tensor, option_mask: torch.Tensor, name: str) -> torch.Tensor:
    if probs.shape != option_mask.shape:
        raise ValueError(f"{name}与选项掩码的形状必须一致")
    valid_probs = torch.where(option_mask, probs.to(torch.float32), 0.0)
    if not torch.isfinite(valid_probs).all() or torch.any((valid_probs < 0) | (valid_probs > 1)):
        raise ValueError(f"有效选项的{name}必须是 [0, 1] 范围内的有限值")
    return valid_probs


def _validate_loss_parameters(alpha: float, beta: float, eps: float) -> None:
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha 必须是 [0, 1] 范围内的有限值")
    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError("beta 必须是非负的有限值")
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps 必须是有限的正数")


def sft_decision_loss(
    log_probs: torch.Tensor,
    target_probs: torch.Tensor,
    option_mask: torch.Tensor,
) -> torch.Tensor:
    option_mask = option_mask.to(dtype=torch.bool, device=log_probs.device)
    targets = normalize_target_masses(target_probs, option_mask)
    safe_log_probs = _validated_log_probs(log_probs, option_mask)
    per_decision = -(targets * safe_log_probs).sum(dim=-1)
    loss = per_decision.mean()
    if not torch.isfinite(loss):
        raise ValueError("SFT 损失必须为有限值")
    return loss


def proper_scoring_loss(
    probs: torch.Tensor,
    log_probs: torch.Tensor,
    ref_probs: torch.Tensor,
    target_probs: torch.Tensor,
    option_mask: torch.Tensor,
    alpha: float = 0.5,
    beta: float = 0.01,
    eps: float = 1e-12,
) -> torch.Tensor:
    _validate_loss_parameters(alpha, beta, eps)
    option_mask = option_mask.to(dtype=torch.bool, device=probs.device)
    mask_f = option_mask.to(torch.float32)
    p = _validated_probs(probs, option_mask, "预测概率")
    r = normalize_target_masses(target_probs, option_mask)
    safe_lp = _validated_log_probs(log_probs, option_mask)

    quad = 0.5 * alpha * ((p - r) ** 2 * mask_f).sum(dim=-1)
    log_term = -(1.0 - alpha) * (r * safe_lp).sum(dim=-1)

    ref_p = _validated_probs(ref_probs.detach(), option_mask, "参考概率").clamp_min(eps)
    ref_lp = torch.where(option_mask, torch.log(ref_p), torch.zeros_like(p))
    kl = (p * (safe_lp - ref_lp) * mask_f).sum(dim=-1)
    loss = (quad + log_term + beta * kl).mean()
    if not torch.isfinite(loss):
        raise ValueError("严格恰当评分损失必须为有限值")
    return loss


def rlcd_loss(
    probs: torch.Tensor,
    log_probs: torch.Tensor,
    ref_probs: torch.Tensor,
    target_probs: torch.Tensor,
    option_mask: torch.Tensor,
    alpha: float = 0.5,
    beta: float = 0.01,
    epsilon: float = 0.1,
    num_draws: int = 16,
    generator: torch.Generator | None = None,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, float]]:
    _validate_loss_parameters(alpha, beta, eps)
    if not math.isfinite(epsilon) or not 0.0 < epsilon <= 1.0 or num_draws < 1:
        raise ValueError("epsilon 需为 (0, 1] 范围内的有限值，num_draws 需为正整数")

    option_mask = option_mask.to(dtype=torch.bool, device=probs.device)
    mask_f = option_mask.to(torch.float32)
    p = _validated_probs(probs, option_mask, "预测概率")
    r = normalize_target_masses(target_probs, option_mask)
    safe_lp = _validated_log_probs(log_probs, option_mask)

    # 精确解析项: (alpha / 2) * ||p||_2^2 + beta * KL(p || p_SFT)
    exact_quad = 0.5 * alpha * (p ** 2).sum(dim=-1)
    ref_p = _validated_probs(ref_probs.detach(), option_mask, "参考概率").clamp_min(eps)
    ref_lp = torch.where(option_mask, torch.log(ref_p), torch.zeros_like(p))
    kl_term = (p * (safe_lp - ref_lp) * mask_f).sum(dim=-1)
    exact_term = exact_quad + beta * kl_term

    # 采样二值反馈项（Algorithm 1）
    with torch.no_grad():
        k_valid = mask_f.sum(dim=-1, keepdim=True)
        mu = ((1.0 - epsilon) * p.detach() + (epsilon / k_valid)) * mask_f
        mu = mu / mu.sum(dim=-1, keepdim=True)

        # 独立有放回采样 G 个动作，单次采样真实结果 y ~ Cat(r)
        draws = torch.multinomial(mu, num_samples=num_draws, replacement=True, generator=generator)
        outcomes = torch.multinomial(r, num_samples=1, replacement=True, generator=generator)
        matches = (draws == outcomes).to(torch.float32)

        p_drawn = torch.gather(p.detach(), dim=-1, index=draws)
        mu_drawn = torch.gather(mu, dim=-1, index=draws).clamp_min(eps)
        w_g = p_drawn / mu_drawn
        k_g = matches * (alpha * w_g + (1.0 - alpha) / mu_drawn)

        if num_draws > 1:
            k_sum = k_g.sum(dim=-1, keepdim=True)
            b_g = (k_sum - k_g) / float(num_draws - 1)
        else:
            b_g = torch.zeros_like(k_g)
        coeff = (k_g - w_g * b_g).detach()

    drawn_log_probs = torch.gather(safe_lp, dim=-1, index=draws)
    sample_term = -(coeff * drawn_log_probs).mean(dim=-1)
    loss = (exact_term + sample_term).mean()
    if not torch.isfinite(loss):
        raise ValueError("RLCD 损失必须为有限值")

    metrics = {
        "loss": float(loss.detach().item()),
        "exact_quad": float(exact_quad.detach().mean().item()),
        "kl": float(kl_term.detach().mean().item()),
        "match_rate": float(matches.mean().item()),
    }
    return loss, metrics
