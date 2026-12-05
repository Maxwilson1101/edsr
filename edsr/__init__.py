"""Multiple linear regression demo package for local and Colab training."""

from edsr.config import (
    DataConfig,
    ExperimentConfig,
    TrainingConfig,
    load_config,
    save_config,
)
from edsr.data import SyntheticLinearData, generate_linear_data
from edsr.eval import EvalResult, evaluate_model
from edsr.model import MultipleLinearRegression
from edsr.train import TrainResult, plot_loss_curve, resolve_device, train_model

__all__ = [
    "DataConfig",
    "EvalResult",
    "ExperimentConfig",
    "MultipleLinearRegression",
    "SyntheticLinearData",
    "TrainResult",
    "TrainingConfig",
    "evaluate_model",
    "generate_linear_data",
    "load_config",
    "plot_loss_curve",
    "resolve_device",
    "save_config",
    "train_model",
]
