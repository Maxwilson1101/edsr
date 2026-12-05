"""Training loop, device selection, and loss curve plotting."""

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from edsr.config import ExperimentConfig, save_config
from edsr.data import generate_linear_data
from edsr.model import MultipleLinearRegression


@dataclass(frozen=True)
class TrainResult:
    """Summary of training metrics, learned parameters, and artifact paths."""

    train_losses: list[float]
    val_losses: list[float]
    true_weight: list[float]
    learned_weight: list[float]
    true_bias: float
    learned_bias: float
    checkpoint_path: Path
    plot_path: Path
    config_path: Path
    device: str


def resolve_device(device: str = "auto") -> torch.device:
    """Resolve the execution device, preferring CUDA, then MPS, then CPU."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def plot_loss_curve(
    train_losses: list[float],
    val_losses: list[float],
    output_path: Path,
) -> Path:
    """Plot and save training and validation MSE loss curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(train_losses) + 1))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, train_losses, label="Train MSE", linewidth=2)
    ax.plot(epochs, val_losses, label="Val MSE", linewidth=2, linestyle="--")
    ax.set_title("Multiple Linear Regression Training Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def train_model(config: ExperimentConfig) -> TrainResult:
    """Train a multiple linear regression model and save run artifacts."""
    if config.training.epochs < 1:
        raise ValueError("epochs must be at least 1.")
    if config.training.batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if config.training.lr <= 0.0:
        raise ValueError("lr must be positive.")

    torch.manual_seed(config.seed)
    device = resolve_device(config.device)

    data = generate_linear_data(
        num_samples=config.data.num_samples,
        num_features=config.data.num_features,
        noise_std=config.data.noise_std,
        val_ratio=config.data.val_ratio,
        seed=config.seed,
    )

    train_dataset = TensorDataset(data.x_train, data.y_train)
    loader_generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        generator=loader_generator,
    )

    x_val = data.x_val.to(device)
    y_val = data.y_val.to(device)

    model = MultipleLinearRegression(in_features=config.data.num_features).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr)

    train_losses: list[float] = []
    val_losses: list[float] = []

    for _ in range(config.training.epochs):
        model.train()
        running_loss = 0.0
        seen_samples = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            preds = model(x_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

            batch_count = x_batch.shape[0]
            running_loss += float(loss.item()) * batch_count
            seen_samples += batch_count

        train_losses.append(running_loss / seen_samples)

        model.eval()
        with torch.no_grad():
            val_preds = model(x_val)
            val_loss = float(criterion(val_preds, y_val).item())
        val_losses.append(val_loss)

    checkpoint_path = model.save_weights(config.checkpoint_path)
    plot_path = plot_loss_curve(
        train_losses=train_losses,
        val_losses=val_losses,
        output_path=config.plot_path,
    )
    config_path = save_config(config, config.config_snapshot_path)

    learned_weight = model.linear.weight.detach().cpu().squeeze(0).tolist()
    learned_bias = float(model.linear.bias.detach().cpu().item())
    true_weight = data.true_weight.detach().cpu().squeeze(1).tolist()
    true_bias = float(data.true_bias.detach().cpu().item())

    return TrainResult(
        train_losses=train_losses,
        val_losses=val_losses,
        true_weight=true_weight,
        learned_weight=learned_weight,
        true_bias=true_bias,
        learned_bias=learned_bias,
        checkpoint_path=checkpoint_path,
        plot_path=plot_path,
        config_path=config_path,
        device=str(device),
    )
