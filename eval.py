"""Super-resolution datasets, benchmark evaluation harness, and visual comparison."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Literal

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from config import AppConfig, get_device, load_config
from model import EDSR

matplotlib.use("Agg")
import matplotlib.pyplot as plt


class SyntheticSRDataset(Dataset[tuple[Tensor, Tensor]]):
    """Deterministic synthetic LR/HR image pair dataset in [0, 1]."""

    def __init__(
        self,
        num_samples: int,
        lr_size: int,
        scale: int,
        in_channels: int,
        seed: int,
    ) -> None:
        super().__init__()
        hr_size = lr_size * scale
        gen = torch.Generator().manual_seed(seed)

        grid_y, grid_x = torch.meshgrid(
            torch.linspace(0.0, 2.0 * math.pi, hr_size),
            torch.linspace(0.0, 2.0 * math.pi, hr_size),
            indexing="ij",
        )

        hr_list: list[Tensor] = []
        for _ in range(num_samples):
            channels: list[Tensor] = []
            for _ in range(in_channels):
                freq_x = float(torch.empty(1).uniform_(1.0, 4.0, generator=gen).item())
                freq_y = float(torch.empty(1).uniform_(1.0, 4.0, generator=gen).item())
                phase = float(
                    torch.empty(1).uniform_(0.0, 2.0 * math.pi, generator=gen).item()
                )
                pattern = 0.5 + 0.5 * torch.sin(
                    freq_x * grid_x + freq_y * grid_y + phase
                )
                channels.append(pattern)
            hr_list.append(torch.stack(channels, dim=0))

        self.hr = torch.stack(hr_list, dim=0).to(torch.float32)
        self.lr = F.interpolate(
            self.hr,
            size=(lr_size, lr_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)

    def __len__(self) -> int:
        return int(self.hr.shape[0])

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.lr[index], self.hr[index]


class DIV2KDataset(Dataset[tuple[Tensor, Tensor]]):
    """DIV2K paired LR/HR PNG dataset with EDSR patch cropping and augmentation."""

    def __init__(
        self,
        data_dir: str | Path,
        split: Literal["train", "valid"],
        scale: int,
        lr_patch_size: int = 48,
        *,
        augment: bool = True,
        repeat: int = 1,
    ) -> None:
        super().__init__()
        root = Path(data_dir)
        hr_dir = root / f"DIV2K_{split}_HR"
        lr_dir = root / f"DIV2K_{split}_LR_bicubic" / f"X{scale}"

        if not hr_dir.is_dir():
            raise FileNotFoundError(
                f"DIV2K HR directory not found: {hr_dir}. "
                f"Run `uv run python scripts/restore_datasets.py --data-root {root} --scales {scale}`."
            )
        if not lr_dir.is_dir():
            raise FileNotFoundError(
                f"DIV2K LR directory not found: {lr_dir}. "
                f"Run `uv run python scripts/restore_datasets.py --data-root {root} --scales {scale}`."
            )

        npy_hr_dir = root / "npy" / f"DIV2K_{split}_HR"
        npy_lr_dir = root / "npy" / f"DIV2K_{split}_LR_bicubic" / f"X{scale}"

        pairs: list[tuple[Path, Path]] = []
        for hr_path in sorted(hr_dir.glob("*.png")):
            lr_path = lr_dir / f"{hr_path.stem}x{scale}.png"
            if not lr_path.is_file():
                alt_path = lr_dir / hr_path.name
                if alt_path.is_file():
                    lr_path = alt_path
                else:
                    raise FileNotFoundError(
                        f"Missing LR image for {hr_path.name}: expected {lr_path}"
                    )
            npy_hr = npy_hr_dir / f"{hr_path.stem}.npy"
            npy_lr = npy_lr_dir / f"{lr_path.stem}.npy"
            if npy_hr.is_file() and npy_lr.is_file():
                pairs.append((npy_lr, npy_hr))
            else:
                pairs.append((lr_path, hr_path))

        if not pairs:
            raise FileNotFoundError(f"No PNG images found in {hr_dir}")

        self.pairs = pairs
        self.split = split
        self.scale = scale
        self.lr_patch_size = lr_patch_size
        self.augment = augment and (split == "train")
        self.repeat = max(1, repeat) if split == "train" else 1

    def __len__(self) -> int:
        return len(self.pairs) * self.repeat

    @staticmethod
    def _load_rgb_array(path: Path) -> np.ndarray:
        if path.suffix == ".npy":
            return np.load(path, mmap_mode="r")
        with Image.open(path) as img:
            return np.array(img.convert("RGB"), dtype=np.uint8, copy=True)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        lr_path, hr_path = self.pairs[index % len(self.pairs)]
        lr_raw = self._load_rgb_array(lr_path)
        hr_raw = self._load_rgb_array(hr_path)

        lr_h, lr_w = lr_raw.shape[:2]

        if self.split == "train":
            ps = self.lr_patch_size
            if lr_h < ps or lr_w < ps:
                raise ValueError(
                    f"LR image {lr_path} ({lr_h}x{lr_w}) smaller than lr_patch_size={ps}"
                )
            top = random.randint(0, lr_h - ps)
            left = random.randint(0, lr_w - ps)
            hr_top = top * self.scale
            hr_left = left * self.scale
            hr_ps = ps * self.scale
            lr_np = np.array(lr_raw[top : top + ps, left : left + ps], copy=True)
            hr_np = np.array(
                hr_raw[hr_top : hr_top + hr_ps, hr_left : hr_left + hr_ps], copy=True
            )

            if self.augment:
                if random.random() < 0.5:
                    lr_np = np.ascontiguousarray(lr_np[:, ::-1, :])
                    hr_np = np.ascontiguousarray(hr_np[:, ::-1, :])
                if random.random() < 0.5:
                    lr_np = np.ascontiguousarray(lr_np[::-1, :, :])
                    hr_np = np.ascontiguousarray(hr_np[::-1, :, :])
                if random.random() < 0.5:
                    lr_np = np.ascontiguousarray(lr_np.transpose(1, 0, 2))
                    hr_np = np.ascontiguousarray(hr_np.transpose(1, 0, 2))
        else:
            lr_np = np.array(lr_raw, copy=True)
            hr_np = np.array(
                hr_raw[: lr_h * self.scale, : lr_w * self.scale], copy=True
            )

        lr_tensor = (
            torch.from_numpy(np.ascontiguousarray(lr_np))
            .permute(2, 0, 1)
            .to(torch.float32)
            .div_(255.0)
        )
        hr_tensor = (
            torch.from_numpy(np.ascontiguousarray(hr_np))
            .permute(2, 0, 1)
            .to(torch.float32)
            .div_(255.0)
        )
        return lr_tensor, hr_tensor


def rgb_to_y(img: Tensor) -> Tensor:
    """Convert [B, 3, H, W] RGB tensor in [0, 1] to BT.601 luminance Y channel."""
    if img.shape[1] != 3:
        return img
    r, g, b = img[:, 0:1], img[:, 1:2], img[:, 2:3]
    return (65.481 * r + 128.553 * g + 24.966 * b + 16.0) / 255.0


def shave_tensor(img: Tensor, border: int) -> Tensor:
    """Shave `border` pixels from all four spatial edges when spatial size allows."""
    if border <= 0:
        return img
    if img.shape[-2] <= 2 * border or img.shape[-1] <= 2 * border:
        return img
    return img[..., border:-border, border:-border]


def _prepare_metric_tensors(
    pred: Tensor,
    target: Tensor,
    *,
    shave: int = 0,
    y_channel: bool = False,
) -> tuple[Tensor, Tensor]:
    pred_f = pred.detach().to(torch.float32).clamp(0.0, 1.0)
    target_f = target.detach().to(torch.float32).clamp(0.0, 1.0)
    if y_channel and pred_f.shape[1] == 3:
        pred_f = rgb_to_y(pred_f)
        target_f = rgb_to_y(target_f)
    if shave > 0:
        pred_f = shave_tensor(pred_f, shave)
        target_f = shave_tensor(target_f, shave)
    return pred_f, target_f


def compute_psnr(
    pred: Tensor,
    target: Tensor,
    *,
    shave: int = 0,
    y_channel: bool = False,
) -> float:
    """Compute mean PSNR (dB) over a batch in [0, 1]."""
    pred_f, target_f = _prepare_metric_tensors(
        pred, target, shave=shave, y_channel=y_channel
    )
    mse = float(F.mse_loss(pred_f, target_f).item())
    if mse <= 0.0:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_window(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    coords = (
        torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    )
    g = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    window_2d = torch.outer(g, g)
    return window_2d.view(1, 1, window_size, window_size).expand(channels, 1, -1, -1)


def compute_ssim(
    pred: Tensor,
    target: Tensor,
    *,
    shave: int = 0,
    y_channel: bool = False,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute pure-PyTorch Gaussian-windowed SSIM in [0, 1]."""
    pred_f, target_f = _prepare_metric_tensors(
        pred, target, shave=shave, y_channel=y_channel
    )
    _, channels, height, width = pred_f.shape
    win = min(window_size, height, width)
    if win % 2 == 0:
        win = max(1, win - 1)

    window = _gaussian_window(win, sigma, channels, pred_f.device, pred_f.dtype)
    padding = win // 2

    mu1 = F.conv2d(pred_f, window, padding=padding, groups=channels)
    mu2 = F.conv2d(target_f, window, padding=padding, groups=channels)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(pred_f * pred_f, window, padding=padding, groups=channels) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(target_f * target_f, window, padding=padding, groups=channels) - mu2_sq
    )
    sigma12 = (
        F.conv2d(pred_f * target_f, window, padding=padding, groups=channels) - mu1_mu2
    )

    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return float(ssim_map.mean().item())


def benchmark_inference_ms(
    model: nn.Module,
    device: torch.device,
    input_shape: tuple[int, int, int, int],
    *,
    warmup: int = 5,
    iters: int = 20,
) -> float:
    """Measure average forward inference latency in milliseconds."""
    dummy = torch.randn(input_shape, device=device, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(iters):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / iters


def _center_crop_chw(img: Tensor, max_size: int = 256) -> Tensor:
    _, h, w = img.shape
    crop_h = min(h, max_size)
    crop_w = min(w, max_size)
    top = (h - crop_h) // 2
    left = (w - crop_w) // 2
    return img[:, top : top + crop_h, left : left + crop_w]


def _to_display_rgb(img: Tensor) -> np.ndarray:
    arr = img.detach().cpu().clamp(0.0, 1.0).numpy()
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    return np.transpose(arr[:3], (1, 2, 0))


def save_visual_comparison(
    samples: list[tuple[Tensor, Tensor, Tensor]],
    output_path: Path,
) -> None:
    """Save a 4-column visual comparison grid: Bicubic, EDSR, GT, |Error| x5."""
    if not samples:
        return
    num_rows = len(samples)
    fig, axes = plt.subplots(
        num_rows,
        4,
        figsize=(12, 3 * num_rows),
        squeeze=False,
    )
    titles = ("Bicubic", "EDSR", "Ground Truth", "|EDSR - GT| x5")

    for row_idx, (bicubic, pred, hr) in enumerate(samples):
        bic_crop = _center_crop_chw(bicubic)
        pred_crop = _center_crop_chw(pred)
        hr_crop = _center_crop_chw(hr)

        bic_rgb = _to_display_rgb(bic_crop)
        pred_rgb = _to_display_rgb(pred_crop)
        hr_rgb = _to_display_rgb(hr_crop)
        err_map = np.clip(np.abs(pred_rgb - hr_rgb).mean(axis=-1) * 5.0, 0.0, 1.0)

        row_images: tuple[tuple[np.ndarray, str | None], ...] = (
            (bic_rgb, None),
            (pred_rgb, None),
            (hr_rgb, None),
            (err_map, "inferno"),
        )
        for col_idx, (image, cmap) in enumerate(row_images):
            ax = axes[row_idx][col_idx]
            if cmap is None:
                ax.imshow(image)
            else:
                ax.imshow(image, cmap=cmap, vmin=0.0, vmax=1.0)
            if row_idx == 0:
                ax.set_title(titles[col_idx])
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eval(cfg: AppConfig) -> dict[str, Any]:
    """Evaluate outputs/model.safetensors on the fixed eval split."""
    device = get_device(cfg.train.device)
    output_dir = cfg.output_path
    ckpt_path = output_dir / "model.safetensors"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = EDSR(cfg.model).to(device)
    state_dict = load_file(str(ckpt_path), device=str(device))
    model.load_state_dict(state_dict)
    model.eval()

    if cfg.data.dataset == "div2k":
        dataset: Dataset[tuple[Tensor, Tensor]] = DIV2KDataset(
            data_dir=cfg.data.data_dir,
            split="valid",
            scale=cfg.model.scale,
            lr_patch_size=cfg.data.lr_patch_size,
            augment=False,
        )
        eval_batch_size = 1
        bench_hw = 256
    else:
        dataset = SyntheticSRDataset(
            num_samples=cfg.data.num_eval_samples,
            lr_size=cfg.data.lr_patch_size,
            scale=cfg.model.scale,
            in_channels=cfg.model.in_channels,
            seed=cfg.train.seed + 10_000,
        )
        eval_batch_size = cfg.data.batch_size
        bench_hw = cfg.data.lr_patch_size

    loader = DataLoader(dataset, batch_size=eval_batch_size, shuffle=False)
    criterion = nn.L1Loss()

    shave = cfg.model.scale if cfg.eval.shave_border else 0
    y_channel = cfg.eval.eval_y_channel

    start_time = time.perf_counter()
    total_loss = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_bicubic_psnr = 0.0
    total_bicubic_ssim = 0.0
    total_samples = 0
    visual_samples: list[tuple[Tensor, Tensor, Tensor]] = []

    with torch.no_grad():
        for lr_batch, hr_batch in loader:
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)
            pred = model(lr_batch)
            bicubic = F.interpolate(
                lr_batch,
                size=(hr_batch.shape[-2], hr_batch.shape[-1]),
                mode="bicubic",
                align_corners=False,
            ).clamp(0.0, 1.0)

            loss = float(criterion(pred, hr_batch).item())
            psnr = compute_psnr(pred, hr_batch, shave=shave, y_channel=y_channel)
            ssim = compute_ssim(pred, hr_batch, shave=shave, y_channel=y_channel)
            bic_psnr = compute_psnr(bicubic, hr_batch, shave=shave, y_channel=y_channel)
            bic_ssim = compute_ssim(bicubic, hr_batch, shave=shave, y_channel=y_channel)

            batch_n = int(lr_batch.shape[0])
            total_loss += loss * batch_n
            total_psnr += psnr * batch_n
            total_ssim += ssim * batch_n
            total_bicubic_psnr += bic_psnr * batch_n
            total_bicubic_ssim += bic_ssim * batch_n
            total_samples += batch_n

            if (
                cfg.eval.save_visual
                and len(visual_samples) < cfg.eval.num_visual_samples
            ):
                for i in range(batch_n):
                    if len(visual_samples) >= cfg.eval.num_visual_samples:
                        break
                    visual_samples.append(
                        (
                            bicubic[i].detach().cpu(),
                            pred[i].detach().cpu(),
                            hr_batch[i].detach().cpu(),
                        )
                    )

    eval_seconds = time.perf_counter() - start_time
    infer_ms = benchmark_inference_ms(
        model,
        device,
        (1, cfg.model.in_channels, bench_hw, bench_hw),
        warmup=cfg.eval.benchmark_warmup,
        iters=cfg.eval.benchmark_iters,
    )

    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.eval.save_visual and visual_samples:
        save_visual_comparison(visual_samples, output_dir / "visual_compare.png")

    summary: dict[str, Any] = {
        "val_psnr": round(total_psnr / total_samples, 4),
        "val_ssim": round(total_ssim / total_samples, 6),
        "val_loss": round(total_loss / total_samples, 6),
        "bicubic_psnr": round(total_bicubic_psnr / total_samples, 4),
        "bicubic_ssim": round(total_bicubic_ssim / total_samples, 6),
        "infer_ms": round(infer_ms, 4),
        "num_samples": total_samples,
        "device": str(device),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "eval_seconds": round(eval_seconds, 4),
    }

    eval_path = output_dir / "eval.json"
    eval_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("--- eval summary ---")
    for key, value in summary.items():
        print(f"{key}: {value}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained EDSR checkpoint.")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_eval(cfg)


if __name__ == "__main__":
    main()
