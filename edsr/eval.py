"""Evaluation utilities for saved multiple linear regression checkpoints."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from edsr.config import ExperimentConfig
from edsr.data import generate_linear_data
from edsr.model import MultipleLinearRegression
from edsr.train import resolve_device


@dataclass(frozen=True)
class EvalResult:
    """Validation metrics and parameter error summary for a checkpoint."""

    val_mse: float
    val_mae: float
    r2_score: float
    max_weight_error: float
    bias_error: float
    checkpoint_path: Path
    device: str


def evaluate_model(
    config: ExperimentConfig,
    checkpoint_path: Path | None = None,
) -> EvalResult:
    """Load a safetensors checkpoint and evaluate it on the validation split."""
    resolved_ckpt = checkpoint_path or config.checkpoint_path
    if not resolved_ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {resolved_ckpt}")

    device = resolve_device(config.device)
    data = generate_linear_data(
        num_samples=config.data.num_samples,
        num_features=config.data.num_features,
        noise_std=config.data.noise_std,
        val_ratio=config.data.val_ratio,
        seed=config.seed,
    )

    model = MultipleLinearRegression(in_features=config.data.num_features)
    model.load_weights(resolved_ckpt)
    model = model.to(device)
    model.eval()

    x_val = data.x_val.to(device)
    y_val = data.y_val.to(device)

    with torch.no_grad():
        preds = model(x_val)
        val_mse = float(nn.functional.mse_loss(preds, y_val).item())
        val_mae = float(nn.functional.l1_loss(preds, y_val).item())
        ss_res = float(torch.sum((y_val - preds) ** 2).item())
        ss_tot = float(torch.sum((y_val - torch.mean(y_val)) ** 2).item())
        r2_score = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else 0.0

    learned_weight = model.linear.weight.detach().cpu().transpose(0, 1)
    learned_bias = float(model.linear.bias.detach().cpu().item())
    max_weight_error = float(
        torch.max(torch.abs(learned_weight - data.true_weight)).item()
    )
    bias_error = abs(learned_bias - float(data.true_bias.item()))

    return EvalResult(
        val_mse=val_mse,
        val_mae=val_mae,
        r2_score=r2_score,
        max_weight_error=max_weight_error,
        bias_error=bias_error,
        checkpoint_path=resolved_ckpt,
        device=str(device),
    )
