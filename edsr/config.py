"""YAML configuration loading and serialization for experiments."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    """Dataset generation settings."""

    num_samples: int = 1000
    num_features: int = 5
    noise_std: float = 0.1
    val_ratio: float = 0.2


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization and artifact naming settings."""

    epochs: int = 100
    batch_size: int = 64
    lr: float = 0.05
    checkpoint_filename: str = "model.safetensors"
    plot_filename: str = "loss_curve.png"


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level experiment configuration."""

    run_name: str = "linear_baseline"
    output_root: Path = Path("outputs")
    seed: int = 42
    device: str = "auto"
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    @property
    def run_dir(self) -> Path:
        """Directory storing all artifacts for this run."""
        return self.output_root / self.run_name

    @property
    def checkpoint_dir(self) -> Path:
        """Directory storing model checkpoints for this run."""
        return self.run_dir / "checkpoints"

    @property
    def checkpoint_path(self) -> Path:
        """Path to the saved safetensors checkpoint."""
        return self.checkpoint_dir / self.training.checkpoint_filename

    @property
    def plot_path(self) -> Path:
        """Path to the saved loss curve image."""
        return self.run_dir / self.training.plot_filename

    @property
    def config_snapshot_path(self) -> Path:
        """Path to the saved YAML config snapshot for this run."""
        return self.run_dir / "config.yaml"

    def to_dict(self) -> dict[str, Any]:
        """Convert config to a YAML-serializable dictionary."""
        return {
            "run_name": self.run_name,
            "output_root": str(self.output_root),
            "seed": self.seed,
            "device": self.device,
            "data": {
                "num_samples": self.data.num_samples,
                "num_features": self.data.num_features,
                "noise_std": self.data.noise_std,
                "val_ratio": self.data.val_ratio,
            },
            "training": {
                "epochs": self.training.epochs,
                "batch_size": self.training.batch_size,
                "lr": self.training.lr,
                "checkpoint_filename": self.training.checkpoint_filename,
                "plot_filename": self.training.plot_filename,
            },
        }


def load_config(path: Path) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file."""
    with path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")

    data_raw = raw.get("data", {})
    training_raw = raw.get("training", {})

    return ExperimentConfig(
        run_name=str(raw.get("run_name", "linear_baseline")),
        output_root=Path(raw.get("output_root", "outputs")),
        seed=int(raw.get("seed", 42)),
        device=str(raw.get("device", "auto")),
        data=DataConfig(
            num_samples=int(data_raw.get("num_samples", 1000)),
            num_features=int(data_raw.get("num_features", 5)),
            noise_std=float(data_raw.get("noise_std", 0.1)),
            val_ratio=float(data_raw.get("val_ratio", 0.2)),
        ),
        training=TrainingConfig(
            epochs=int(training_raw.get("epochs", 100)),
            batch_size=int(training_raw.get("batch_size", 64)),
            lr=float(training_raw.get("lr", 0.05)),
            checkpoint_filename=str(
                training_raw.get("checkpoint_filename", "model.safetensors")
            ),
            plot_filename=str(training_raw.get("plot_filename", "loss_curve.png")),
        ),
    )


def save_config(config: ExperimentConfig, path: Path) -> Path:
    """Save an ExperimentConfig snapshot to YAML."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config.to_dict(), file, sort_keys=False)
    return path
