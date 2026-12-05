"""Unit tests for config, synthetic data, linear model, training, and evaluation."""

from pathlib import Path

import pytest
import torch
from jaxtyping import TypeCheckError

from edsr.config import (
    DataConfig,
    ExperimentConfig,
    TrainingConfig,
    load_config,
    save_config,
)
from edsr.data import generate_linear_data
from edsr.eval import evaluate_model
from edsr.model import MultipleLinearRegression
from edsr.train import train_model


def test_config_yaml_roundtrip(tmp_path: Path) -> None:
    config = ExperimentConfig(
        run_name="test_run",
        output_root=tmp_path / "outputs",
        seed=99,
        device="cpu",
        data=DataConfig(num_samples=200, num_features=4, noise_std=0.05, val_ratio=0.2),
        training=TrainingConfig(epochs=20, batch_size=16, lr=0.02),
    )

    yaml_path = save_config(config, tmp_path / "config.yaml")
    loaded = load_config(yaml_path)

    assert loaded == config
    assert loaded.checkpoint_path == (
        tmp_path / "outputs" / "test_run" / "checkpoints" / "model.safetensors"
    )
    assert loaded.plot_path == tmp_path / "outputs" / "test_run" / "loss_curve.png"


def test_generate_linear_data_shapes_and_reproducibility() -> None:
    data_a = generate_linear_data(
        num_samples=100, num_features=4, noise_std=0.05, val_ratio=0.2, seed=7
    )
    data_b = generate_linear_data(
        num_samples=100, num_features=4, noise_std=0.05, val_ratio=0.2, seed=7
    )

    assert data_a.x_train.shape == (80, 4)
    assert data_a.y_train.shape == (80, 1)
    assert data_a.x_val.shape == (20, 4)
    assert data_a.y_val.shape == (20, 1)
    assert data_a.true_weight.shape == (4, 1)
    assert data_a.true_bias.shape == (1,)

    assert torch.equal(data_a.x_train, data_b.x_train)
    assert torch.equal(data_a.y_train, data_b.y_train)
    assert torch.equal(data_a.true_weight, data_b.true_weight)
    assert torch.equal(data_a.true_bias, data_b.true_bias)


def test_model_forward_and_safetensors_roundtrip(tmp_path: Path) -> None:
    model = MultipleLinearRegression(in_features=3)
    x = torch.randn((8, 3), dtype=torch.float32)
    out = model(x)
    assert out.shape == (8, 1)

    weights_path = tmp_path / "checkpoints" / "weights.safetensors"
    saved_path = model.save_weights(weights_path)
    assert saved_path == weights_path
    assert weights_path.exists()

    reloaded = MultipleLinearRegression(in_features=3)
    reloaded.load_weights(weights_path)
    assert torch.allclose(reloaded(x), out)


def test_model_rejects_invalid_input_rank() -> None:
    model = MultipleLinearRegression(in_features=3)
    bad_input = torch.randn((3,), dtype=torch.float32)

    with pytest.raises(TypeCheckError):
        model(bad_input)


def test_train_and_eval_write_expected_run_layout(tmp_path: Path) -> None:
    config = ExperimentConfig(
        run_name="smoke_run",
        output_root=tmp_path / "outputs",
        seed=123,
        device="cpu",
        data=DataConfig(num_samples=400, num_features=3, noise_std=0.05, val_ratio=0.2),
        training=TrainingConfig(epochs=60, batch_size=32, lr=0.1),
    )

    train_result = train_model(config)

    assert len(train_result.train_losses) == 60
    assert len(train_result.val_losses) == 60
    assert train_result.val_losses[-1] < train_result.val_losses[0] * 0.1
    assert train_result.checkpoint_path == (
        tmp_path / "outputs" / "smoke_run" / "checkpoints" / "model.safetensors"
    )
    assert train_result.checkpoint_path.exists()
    assert train_result.plot_path.exists()
    assert train_result.plot_path.stat().st_size > 0
    assert train_result.config_path.exists()

    eval_result = evaluate_model(config)
    assert eval_result.val_mse == pytest.approx(train_result.val_losses[-1], rel=1e-5)
    assert eval_result.r2_score > 0.95
    assert eval_result.max_weight_error < 0.1
    assert eval_result.bias_error < 0.1
