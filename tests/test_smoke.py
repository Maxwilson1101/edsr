"""Fast CPU smoke tests for the minimal EDSR training and evaluation workflow."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from config import AppConfig, DataConfig, ModelConfig, TrainConfig
from eval import run_eval
from model import EDSR
from train import run_train, seed_everything


def _smoke_config(output_dir: Path) -> AppConfig:
    return AppConfig(
        model=ModelConfig(
            in_channels=3,
            num_features=8,
            num_blocks=2,
            scale=2,
            res_scale=0.1,
        ),
        data=DataConfig(
            num_train_samples=4,
            num_eval_samples=2,
            lr_patch_size=8,
            batch_size=2,
        ),
        train=TrainConfig(
            seed=7,
            max_steps=2,
            lr=0.01,
            device="cpu",
            use_amp=False,
            log_every=1,
            time_budget_s=None,
        ),
        output_dir=str(output_dir),
    )


@pytest.mark.smoke
def test_edsr_forward_shape() -> None:
    cfg = ModelConfig(in_channels=3, num_features=8, num_blocks=2, scale=2)
    model = EDSR(cfg)
    x = torch.randn(2, 3, 8, 8)
    y = model(x)
    assert y.shape == (2, 3, 16, 16)
    assert torch.isfinite(y).all()


@pytest.mark.smoke
def test_train_and_eval_smoke(tmp_path: Path) -> None:
    cfg = _smoke_config(tmp_path)

    train_summary = run_train(cfg)
    assert train_summary["steps"] == 2
    assert math.isfinite(train_summary["final_loss"])

    ckpt_path = tmp_path / "model.safetensors"
    metrics_path = tmp_path / "metrics.jsonl"
    assert ckpt_path.is_file()
    assert metrics_path.is_file()
    assert not (tmp_path / "config.yaml").exists()

    metric_lines = metrics_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(metric_lines) == 2
    assert json.loads(metric_lines[-1])["step"] == 2

    eval_summary = run_eval(cfg)
    assert math.isfinite(eval_summary["val_psnr"])
    assert math.isfinite(eval_summary["val_loss"])
    assert eval_summary["num_samples"] == 2

    eval_path = tmp_path / "eval.json"
    assert eval_path.is_file()
    loaded_eval = json.loads(eval_path.read_text(encoding="utf-8"))
    assert loaded_eval["val_psnr"] == eval_summary["val_psnr"]


@pytest.mark.smoke
def test_weights_update_and_safetensors_roundtrip(tmp_path: Path) -> None:
    cfg = _smoke_config(tmp_path)

    seed_everything(cfg.train.seed)
    init_model = EDSR(cfg.model)
    init_weights = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    run_train(cfg)

    loaded_state = load_file(str(tmp_path / "model.safetensors"), device="cpu")
    changed = any(
        not torch.equal(init_weights[k], loaded_state[k]) for k in init_weights
    )
    assert changed, "Model weights did not update during training."

    reloaded_a = EDSR(cfg.model)
    reloaded_b = EDSR(cfg.model)
    reloaded_a.load_state_dict(loaded_state)
    reloaded_b.load_state_dict(
        load_file(str(tmp_path / "model.safetensors"), device="cpu")
    )
    reloaded_a.eval()
    reloaded_b.eval()

    x = torch.randn(1, 3, 8, 8)
    with torch.no_grad():
        assert torch.equal(reloaded_a(x), reloaded_b(x))
