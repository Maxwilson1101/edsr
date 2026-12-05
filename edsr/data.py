"""Synthetic dataset generation for multiple linear regression."""

from dataclasses import dataclass

import torch
from beartype import beartype
from jaxtyping import Float, jaxtyped
from torch import Tensor


@dataclass(frozen=True)
class SyntheticLinearData:
    """Container for synthetic multiple linear regression splits and ground truth."""

    x_train: Float[Tensor, "n_train n_features"]
    y_train: Float[Tensor, "n_train 1"]
    x_val: Float[Tensor, "n_val n_features"]
    y_val: Float[Tensor, "n_val 1"]
    true_weight: Float[Tensor, "n_features 1"]
    true_bias: Float[Tensor, "1"]


@jaxtyped(typechecker=beartype)
def generate_linear_data(
    num_samples: int = 1000,
    num_features: int = 5,
    noise_std: float = 0.1,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> SyntheticLinearData:
    """Generate synthetic multiple linear regression data: y = Xw + b + noise."""
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2.")
    if num_features < 1:
        raise ValueError("num_features must be at least 1.")
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative.")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be strictly between 0 and 1.")

    generator = torch.Generator().manual_seed(seed)

    true_weight = torch.randn(
        (num_features, 1), generator=generator, dtype=torch.float32
    )
    true_bias = torch.randn((1,), generator=generator, dtype=torch.float32)

    x = torch.randn(
        (num_samples, num_features), generator=generator, dtype=torch.float32
    )
    noise = (
        torch.randn((num_samples, 1), generator=generator, dtype=torch.float32)
        * noise_std
    )
    y = x @ true_weight + true_bias + noise

    num_val = max(1, int(num_samples * val_ratio))
    num_train = num_samples - num_val
    if num_train < 1:
        raise ValueError("num_samples is too small for the given val_ratio.")

    return SyntheticLinearData(
        x_train=x[:num_train],
        y_train=y[:num_train],
        x_val=x[num_train:],
        y_val=y[num_train:],
        true_weight=true_weight,
        true_bias=true_bias,
    )
