"""Fixed synthetic super-resolution benchmark and evaluation harness."""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from config import AppConfig, get_device, load_config
from model import EDSR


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


def compute_psnr(pred: Tensor, target: Tensor) -> float:
    """Compute mean PSNR (dB) over a batch in [0, 1]."""
    pred_clamped = pred.detach().clamp(0.0, 1.0)
    target_clamped = target.detach().clamp(0.0, 1.0)
    mse = float(F.mse_loss(pred_clamped, target_clamped).item())
    if mse <= 0.0:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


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

    dataset = SyntheticSRDataset(
        num_samples=cfg.data.num_eval_samples,
        lr_size=cfg.data.lr_patch_size,
        scale=cfg.model.scale,
        in_channels=cfg.model.in_channels,
        seed=cfg.train.seed + 10_000,
    )
    loader = DataLoader(dataset, batch_size=cfg.data.batch_size, shuffle=False)
    criterion = nn.L1Loss()

    start_time = time.perf_counter()
    total_loss = 0.0
    total_psnr = 0.0
    total_samples = 0

    with torch.no_grad():
        for lr_batch, hr_batch in loader:
            lr_batch = lr_batch.to(device)
            hr_batch = hr_batch.to(device)
            pred = model(lr_batch)
            loss = float(criterion(pred, hr_batch).item())
            psnr = compute_psnr(pred, hr_batch)
            batch_n = int(lr_batch.shape[0])
            total_loss += loss * batch_n
            total_psnr += psnr * batch_n
            total_samples += batch_n

    eval_seconds = time.perf_counter() - start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    summary: dict[str, Any] = {
        "val_psnr": round(total_psnr / total_samples, 4),
        "val_loss": round(total_loss / total_samples, 6),
        "num_samples": total_samples,
        "device": str(device),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "eval_seconds": round(eval_seconds, 4),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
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
