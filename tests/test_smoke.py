"""Fast CPU smoke tests for the EDSR training, evaluation, and dataset pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file
from torch import nn

from config import AppConfig, DataConfig, EvalConfig, ModelConfig, TrainConfig
from eval import DIV2KDataset, compute_ssim, run_eval
from model import EDSR, MeanShift
from train import run_train, seed_everything


def _smoke_config(output_dir: Path) -> AppConfig:
    return AppConfig(
        model=ModelConfig(
            in_channels=3,
            num_features=8,
            num_blocks=2,
            scale=2,
            res_scale=1.0,
            use_mean_shift=True,
        ),
        data=DataConfig(
            dataset="synthetic",
            num_train_samples=4,
            num_eval_samples=2,
            lr_patch_size=8,
            batch_size=2,
            num_workers=0,
            augment=False,
        ),
        train=TrainConfig(
            seed=7,
            max_steps=2,
            lr=0.01,
            lr_decay_steps=1,
            lr_decay_gamma=0.5,
            device="cpu",
            use_amp=False,
            log_every=1,
            time_budget_s=None,
        ),
        eval=EvalConfig(
            shave_border=True,
            eval_y_channel=True,
            benchmark_warmup=1,
            benchmark_iters=2,
            save_visual=True,
            num_visual_samples=2,
        ),
        output_dir=str(output_dir),
    )


@pytest.mark.smoke
@pytest.mark.parametrize("scale", [2, 3, 4])
def test_edsr_forward_shape_and_upsampler(scale: Literal[2, 3, 4]) -> None:
    cfg = ModelConfig(in_channels=3, num_features=8, num_blocks=2, scale=scale)
    model = EDSR(cfg)
    x = torch.randn(2, 3, 8, 8)
    y = model(x)
    assert y.shape == (2, 3, 8 * scale, 8 * scale)
    assert torch.isfinite(y).all()

    pixel_shuffles = [m for m in model.upsampler if isinstance(m, nn.PixelShuffle)]
    if scale == 4:
        assert len(pixel_shuffles) == 2
        assert all(m.upscale_factor == 2 for m in pixel_shuffles)
    else:
        assert len(pixel_shuffles) == 1
        assert pixel_shuffles[0].upscale_factor == scale


@pytest.mark.smoke
def test_mean_shift_roundtrip_and_frozen() -> None:
    sub = MeanShift(rgb_range=1.0, sign=-1)
    add = MeanShift(rgb_range=1.0, sign=1)
    assert all(not p.requires_grad for p in sub.parameters())
    assert all(not p.requires_grad for p in add.parameters())

    x = torch.rand(1, 3, 4, 4)
    y = add(sub(x))
    assert torch.allclose(x, y, atol=1e-6)


@pytest.mark.smoke
def test_compute_ssim_sanity() -> None:
    x = torch.rand(2, 3, 16, 16)
    assert math.isclose(compute_ssim(x, x, shave=2, y_channel=True), 1.0, abs_tol=1e-5)
    noisy = (x + 0.25 * torch.randn_like(x)).clamp(0.0, 1.0)
    assert compute_ssim(noisy, x, shave=2, y_channel=True) < 0.9


@pytest.mark.smoke
def test_div2k_dataset_loader(tmp_path: Path) -> None:
    scale = 2
    for split, count in (("train", 2), ("valid", 1)):
        hr_dir = tmp_path / f"DIV2K_{split}_HR"
        lr_dir = tmp_path / f"DIV2K_{split}_LR_bicubic" / f"X{scale}"
        hr_dir.mkdir(parents=True)
        lr_dir.mkdir(parents=True)
        for idx in range(1, count + 1):
            lr_img = np.full((16, 20, 3), idx * 40, dtype=np.uint8)
            hr_img = np.full((32, 40, 3), idx * 40, dtype=np.uint8)
            Image.fromarray(lr_img).save(lr_dir / f"{idx:04d}x{scale}.png")
            Image.fromarray(hr_img).save(hr_dir / f"{idx:04d}.png")

    train_ds = DIV2KDataset(
        tmp_path, split="train", scale=scale, lr_patch_size=8, augment=True, repeat=3
    )
    assert len(train_ds) == 6
    lr_t, hr_t = train_ds[0]
    assert lr_t.shape == (3, 8, 8)
    assert hr_t.shape == (3, 16, 16)
    assert 0.0 <= float(lr_t.min()) <= float(lr_t.max()) <= 1.0

    valid_ds = DIV2KDataset(
        tmp_path, split="valid", scale=scale, lr_patch_size=8, augment=False
    )
    assert len(valid_ds) == 1
    v_lr, v_hr = valid_ds[0]
    assert v_lr.shape == (3, 16, 20)
    assert v_hr.shape == (3, 32, 40)

    # Verify memmap .npy cache path produces identical tensors
    npy_hr_dir = tmp_path / "npy" / "DIV2K_valid_HR"
    npy_lr_dir = tmp_path / "npy" / "DIV2K_valid_LR_bicubic" / f"X{scale}"
    npy_hr_dir.mkdir(parents=True)
    npy_lr_dir.mkdir(parents=True)
    with Image.open(tmp_path / "DIV2K_valid_HR" / "0001.png") as img:
        np.save(npy_hr_dir / "0001.npy", np.array(img.convert("RGB"), dtype=np.uint8))
    with Image.open(
        tmp_path / "DIV2K_valid_LR_bicubic" / f"X{scale}" / f"0001x{scale}.png"
    ) as img:
        np.save(
            npy_lr_dir / f"0001x{scale}.npy",
            np.array(img.convert("RGB"), dtype=np.uint8),
        )
    cached_valid_ds = DIV2KDataset(
        tmp_path, split="valid", scale=scale, lr_patch_size=8, augment=False
    )
    assert cached_valid_ds.pairs[0][0].suffix == ".npy"
    c_lr, c_hr = cached_valid_ds[0]
    assert torch.equal(v_lr, c_lr)
    assert torch.equal(v_hr, c_hr)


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
    step1 = json.loads(metric_lines[0])
    step2 = json.loads(metric_lines[1])
    assert step2["step"] == 2
    assert step2["lr"] < step1["lr"]

    eval_summary = run_eval(cfg)
    assert math.isfinite(eval_summary["val_psnr"])
    assert 0.0 <= eval_summary["val_ssim"] <= 1.0
    assert math.isfinite(eval_summary["bicubic_psnr"])
    assert 0.0 <= eval_summary["bicubic_ssim"] <= 1.0
    assert eval_summary["infer_ms"] > 0.0
    assert math.isfinite(eval_summary["val_loss"])
    assert eval_summary["num_samples"] == 2

    eval_path = tmp_path / "eval.json"
    visual_path = tmp_path / "visual_compare.png"
    assert eval_path.is_file()
    assert visual_path.is_file()
    loaded_eval = json.loads(eval_path.read_text(encoding="utf-8"))
    assert loaded_eval["val_psnr"] == eval_summary["val_psnr"]
    assert loaded_eval["val_ssim"] == eval_summary["val_ssim"]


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
