from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PhysicsLambdaScheduler:
    target_lambda: float
    warmup_epochs: int = 5
    ramp_epochs: int = 10

    def value(self, epoch_index: int) -> float:
        """Return lambda for zero-based epoch index."""

        if epoch_index < self.warmup_epochs:
            return 0.0
        if self.ramp_epochs <= 0:
            return self.target_lambda
        ramp_step = epoch_index - self.warmup_epochs + 1
        fraction = min(1.0, ramp_step / self.ramp_epochs)
        return self.target_lambda * fraction


def masked_mape(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-3,
) -> torch.Tensor:
    pred = torch.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)
    target_clean = torch.nan_to_num(target, nan=0.0, posinf=0.0, neginf=0.0)
    if mask is None:
        mask = torch.isfinite(target).to(pred.dtype)
    else:
        mask = mask.to(device=pred.device, dtype=pred.dtype) * torch.isfinite(target).to(pred.dtype)
    percentage = torch.abs((pred - target_clean) / target_clean.abs().clamp_min(eps))
    denom = mask.sum().clamp_min(eps)
    return 100.0 * (percentage * mask).sum() / denom


def stratified_metric_bucket() -> dict[str, list[float]]:
    return {"quiet": [], "active": []}


def add_metric(metrics: dict[str, list[float]], category: str, value: torch.Tensor | float) -> None:
    bucket = "active" if category == "active" else "quiet"
    if isinstance(value, torch.Tensor):
        value = float(value.detach().cpu())
    metrics.setdefault(bucket, []).append(float(value))


def summarize_metrics(metrics: dict[str, list[float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in ("quiet", "active"):
        values = metrics.get(key, [])
        out[f"{key}_mape"] = float("nan") if not values else sum(values) / len(values)
        out[f"{key}_count"] = float(len(values))
    return out
