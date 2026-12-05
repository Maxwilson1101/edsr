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
            "res_scale": 0.1,
        },
        "data": {
            "num_train_samples": 8,
            "num_eval_samples": 4,
            "lr_patch_size": 8,
            "batch_size": 4,
        },
        "train": {
            "seed": 42,
            "max_steps": 2,
            "lr": 0.001,
            "device": "cpu",
            "use_amp": False,
            "log_every": 1,
            "time_budget_s": None,
        },
        "output_dir": "outputs",
    }


@pytest.mark.smoke
def test_load_default_config() -> None:
    cfg = load_config(Path("config.yaml"))
    assert cfg.model.scale == 2
    assert cfg.train.device == "cuda"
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
        ("train", "lr", -0.01),
        ("train", "max_steps", 0),
        ("train", "time_budget_s", 0.0),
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
