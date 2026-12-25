"""Effective-batch class-weight normalized FP32 cross-entropy loss (Chapter III Eq. 8–9)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from indodiscourse_mtl.config import ConditionSpec


def compute_effective_batch_denominators(
    window_targets: dict[str, torch.Tensor],
    class_weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Compute ``D_{t,W} = sum_{i in W} w_{t, y_{i,t}}`` in FP32 for an effective batch."""
    denominators: dict[str, torch.Tensor] = {}
    for task, targets in window_targets.items():
        w = class_weights[task].to(device=targets.device, dtype=torch.float32)
        denom = w.index_select(0, targets.long()).sum()
        if float(denom.item()) <= 0.0:
            raise ValueError(f"Non-positive denominator for task {task!r}")
        denominators[task] = denom
    return denominators


def compute_microbatch_weighted_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
    denominator: torch.Tensor,
) -> torch.Tensor:
    """Compute ``(1 / D_{t,W}) * sum_{i in b} -w_{t,y_i} log softmax(z_i)_{y_i}`` in FP32."""
    logits_fp32 = logits.float()
    targets_long = targets.long()
    w = class_weights.to(device=logits_fp32.device, dtype=torch.float32)
    denom = denominator.to(device=logits_fp32.device, dtype=torch.float32)
    per_sample_ce = F.cross_entropy(logits_fp32, targets_long, reduction="none")
    sample_weights = w.index_select(0, targets_long)
    return (sample_weights * per_sample_ce).sum() / denom


def compute_microbatch_loss(
    logits_by_task: dict[str, torch.Tensor],
    targets_by_task: dict[str, torch.Tensor],
    class_weights: dict[str, torch.Tensor],
    denominators: dict[str, torch.Tensor],
    condition: ConditionSpec,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Eq. (8) STL or Eq. (9) lambda-weighted MTL loss for one microbatch."""
    task_losses: dict[str, torch.Tensor] = {}
    for task in condition.tasks:
        task_losses[task] = compute_microbatch_weighted_ce(
            logits=logits_by_task[task],
            targets=targets_by_task[task],
            class_weights=class_weights[task],
            denominator=denominators[task],
        )

    if condition.kind == "stl":
        only_task = condition.tasks[0]
        total = task_losses[only_task]
        return total, {only_task: float(total.detach().item())}

    if condition.lambda_tox is None or condition.lambda_pol is None:
        raise ValueError(f"MTL condition {condition.name!r} missing lambda_tox")
    total = (
        condition.lambda_tox * task_losses["toxicity"]
        + condition.lambda_pol * task_losses["polarization"]
    )
    return total, {
        "toxicity": float(task_losses["toxicity"].detach().item()),
        "polarization": float(task_losses["polarization"].detach().item()),
    }
