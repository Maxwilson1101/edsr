"""Tests for strict Pydantic config schema and YAML loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import ValidationError

from config import AppConfig, get_device, load_config


def _valid_raw_config() -> dict[str, Any]:
    return {
        "model": {
            "in_channels": 3,
            "num_features": 16,
            "num_blocks": 2,
            "scale": 2,
            "res_scale": 1.0,
            "use_mean_shift": True,
            "rgb_mean": [0.4488, 0.4371, 0.4040],
        },
        "data": {
            "dataset": "synthetic",
            "data_dir": "data/div2k",
            "num_train_samples": 8,
            "num_eval_samples": 4,
            "lr_patch_size": 8,
            "batch_size": 4,
            "num_workers": 0,
            "augment": False,
        },
        "train": {
            "seed": 42,
            "max_steps": 2,
            "lr": 0.0001,
            "lr_decay_steps": 10,
            "lr_decay_gamma": 0.5,
            "device": "cpu",
            "use_amp": False,
            "log_every": 1,
            "time_budget_s": None,
        },
        "eval": {
            "shave_border": True,
            "eval_y_channel": True,
            "benchmark_warmup": 1,
            "benchmark_iters": 2,
            "save_visual": True,
            "num_visual_samples": 2,
        },
        "output_dir": "outputs",
    }


@pytest.mark.smoke
def test_load_default_config() -> None:
    cfg = load_config(Path("config.yaml"))
    assert cfg.model.num_features == 64
    assert cfg.model.num_blocks == 16
    assert cfg.model.scale == 2
    assert cfg.model.res_scale == 1.0
    assert cfg.model.use_mean_shift is True
    assert cfg.data.dataset == "div2k"
    assert cfg.data.lr_patch_size == 48
    assert cfg.data.batch_size == 16
    assert cfg.train.lr == 1e-4
    assert cfg.train.device == "cuda"
    assert cfg.train.time_budget_s == 300.0
    assert cfg.output_dir == "outputs"


@pytest.mark.smoke
def test_rejects_extra_field() -> None:
    raw = _valid_raw_config()
    raw["model"]["unexpected_key"] = 123
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


@pytest.mark.smoke
def test_rejects_wrong_types_in_strict_mode() -> None:
    raw = _valid_raw_config()
    raw["model"]["num_features"] = "16"
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)

    raw_bool = _valid_raw_config()
    raw_bool["train"]["max_steps"] = True
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw_bool)


@pytest.mark.smoke
@pytest.mark.parametrize(
    ("section", "field", "bad_value"),
    [
        ("train", "device", "auto"),
        ("model", "scale", 5),
        ("model", "rgb_mean", [0.5, 0.5]),
        ("data", "dataset", "imagenet"),
        ("train", "lr", -0.01),
        ("train", "lr_decay_gamma", 1.5),
        ("train", "max_steps", 0),
        ("train", "time_budget_s", 0.0),
        ("eval", "benchmark_iters", 0),
    ],
)
def test_rejects_invalid_values(section: str, field: str, bad_value: Any) -> None:
    raw = _valid_raw_config()
    raw[section][field] = bad_value
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


@pytest.mark.smoke
def test_get_device_cpu() -> None:
    assert get_device("cpu") == torch.device("cpu")
