"""CLI script for training a multiple linear regression model from a YAML config."""

import argparse
from dataclasses import replace
from pathlib import Path

from edsr.config import ExperimentConfig, load_config
from edsr.train import train_model


def parse_args() -> ExperimentConfig:
    """Load YAML config and apply optional CLI overrides."""
    parser = argparse.ArgumentParser(
        description="Train a synthetic multiple linear regression model."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/linear.yaml"),
        help="Path to the YAML experiment configuration file.",
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)

    args = parser.parse_args()
    config = load_config(args.config)

    training = replace(
        config.training,
        epochs=args.epochs if args.epochs is not None else config.training.epochs,
        batch_size=(
            args.batch_size
            if args.batch_size is not None
            else config.training.batch_size
        ),
        lr=args.lr if args.lr is not None else config.training.lr,
    )
    return replace(
        config,
        run_name=args.run_name if args.run_name is not None else config.run_name,
        output_root=(
            args.output_root if args.output_root is not None else config.output_root
        ),
        device=args.device if args.device is not None else config.device,
        training=training,
    )


def format_floats(values: list[float]) -> str:
    """Format a list of floats for concise console output."""
    return "[" + ", ".join(f"{value:.4f}" for value in values) + "]"


def main() -> None:
    """Run training and print metrics and saved artifact locations."""
    config = parse_args()
    result = train_model(config)

    print(f"Run name:        {config.run_name}")
    print(f"Device:          {result.device}")
    print(
        f"Train MSE:       {result.train_losses[0]:.4f} -> {result.train_losses[-1]:.4f}"
    )
    print(f"Val MSE:         {result.val_losses[0]:.4f} -> {result.val_losses[-1]:.4f}")
    print(f"True weight:     {format_floats(result.true_weight)}")
    print(f"Learned weight:  {format_floats(result.learned_weight)}")
    print(f"True bias:       {result.true_bias:.4f}")
    print(f"Learned bias:    {result.learned_bias:.4f}")
    print(f"Checkpoint:      {result.checkpoint_path}")
    print(f"Loss curve:      {result.plot_path}")
    print(f"Config snapshot: {result.config_path}")


if __name__ == "__main__":
    main()
