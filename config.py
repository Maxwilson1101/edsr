"""Strict Pydantic configuration schema and YAML loader."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field

DeviceType = Literal["cpu", "cuda", "mps"]
DatasetType = Literal["div2k", "synthetic"]


class StrictModel(BaseModel):
    """Base model enforcing strict types, immutability, and no extra fields."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ModelConfig(StrictModel):
    """EDSR model hyperparameters (defaults match EDSR-baseline x2)."""

    in_channels: int = Field(default=3, ge=1)
    num_features: int = Field(default=64, ge=1)
    num_blocks: int = Field(default=16, ge=1)
    scale: Literal[2, 3, 4] = 2
    res_scale: float = Field(default=1.0, gt=0.0)
    use_mean_shift: bool = True
    rgb_mean: list[float] = Field(
        default_factory=lambda: [0.4488, 0.4371, 0.4040],
        min_length=3,
        max_length=3,
    )


class DataConfig(StrictModel):
    """Super-resolution dataset parameters (DIV2K or synthetic)."""

    dataset: DatasetType = "div2k"
    data_dir: str = Field(default="data/div2k", min_length=1)
    num_train_samples: int = Field(default=32, ge=1)
    num_eval_samples: int = Field(default=8, ge=1)
    lr_patch_size: int = Field(default=48, ge=4)
    batch_size: int = Field(default=16, ge=1)
    num_workers: int = Field(default=2, ge=0)
    augment: bool = True


class TrainConfig(StrictModel):
    """Training loop and runtime parameters."""

    seed: int = Field(default=42, ge=0)
    max_steps: int = Field(default=300_000, ge=1)
    lr: float = Field(default=1e-4, gt=0.0)
    lr_decay_steps: int = Field(default=200_000, ge=1)
    lr_decay_gamma: float = Field(default=0.5, gt=0.0, le=1.0)
    device: DeviceType
    use_amp: bool = True
    log_every: int = Field(default=50, ge=1)
    time_budget_s: float | None = Field(default=300.0, gt=0.0)


class EvalConfig(StrictModel):
    """Evaluation metrics, runtime benchmark, and visual comparison settings."""

    shave_border: bool = True
    eval_y_channel: bool = True
    benchmark_warmup: int = Field(default=5, ge=0)
    benchmark_iters: int = Field(default=20, ge=1)
    save_visual: bool = True
    num_visual_samples: int = Field(default=4, ge=1)


class AppConfig(StrictModel):
    """Top-level application configuration."""

    model: ModelConfig
    data: DataConfig
    train: TrainConfig
    eval: EvalConfig = Field(default_factory=EvalConfig)
    output_dir: str = Field(default="outputs", min_length=1)

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Load and strictly validate a YAML config file."""
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in {config_path}, got {type(raw).__name__}")
    return AppConfig.model_validate(raw)


def get_device(device: DeviceType) -> torch.device:
    """Validate and return an explicit PyTorch device without silent fallback."""
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Config requested device='cuda', but CUDA is not available.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Config requested device='mps', but MPS is not available.")
    return torch.device(device)
