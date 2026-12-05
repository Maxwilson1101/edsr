"""CLI script for evaluating a saved multiple linear regression checkpoint."""

import argparse
from dataclasses import replace
from pathlib import Path

from edsr.config import ExperimentConfig, load_config
from edsr.eval import evaluate_model


def parse_args() -> tuple[ExperimentConfig, Path | None]:
    """Load YAML config and optional checkpoint/device overrides."""
    parser = argparse.ArgumentParser(
        description="Evaluate a saved multiple linear regression checkpoint."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/linear.yaml"),
        help="Path to the YAML experiment configuration file.",
    )
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()
    config = load_config(args.config)
    config = replace(
        config,
        run_name=args.run_name if args.run_name is not None else config.run_name,
        device=args.device if args.device is not None else config.device,
    )
    return config, args.checkpoint


def main() -> None:
    """Evaluate the checkpoint and print validation metrics."""
    config, checkpoint_override = parse_args()
    result = evaluate_model(config, checkpoint_path=checkpoint_override)

    print(f"Run name:         {config.run_name}")
    print(f"Device:           {result.device}")
    print(f"Checkpoint:       {result.checkpoint_path}")
    print(f"Val MSE:          {result.val_mse:.4f}")
    print(f"Val MAE:          {result.val_mae:.4f}")
    print(f"R2 score:         {result.r2_score:.4f}")
    print(f"Max weight error: {result.max_weight_error:.4f}")
    print(f"Bias error:       {result.bias_error:.4f}")


if __name__ == "__main__":
    main()
