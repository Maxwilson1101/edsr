"""EDSR training entry point (Lim et al., CVPRW 2017)."""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from config import AppConfig, get_device, load_config
from eval import DIV2KDataset, SyntheticSRDataset
from model import EDSR


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init_fn(worker_id: int) -> None:
    """Ensure deterministic per-worker Python/NumPy seeds."""
    seed = torch.initial_seed() % (2**32)
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)


def run_train(cfg: AppConfig) -> dict[str, Any]:
    """Train EDSR according to cfg and save outputs/model.safetensors + metrics.jsonl."""
    seed_everything(cfg.train.seed)
    device = get_device(cfg.train.device)

    output_dir = cfg.output_path
    output_dir.mkdir(parents=True, exist_ok=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    dl_generator = torch.Generator().manual_seed(cfg.train.seed)
    if cfg.data.dataset == "div2k":
        dataset: Dataset[tuple[Tensor, Tensor]] = DIV2KDataset(
            data_dir=cfg.data.data_dir,
            split="train",
            scale=cfg.model.scale,
            lr_patch_size=cfg.data.lr_patch_size,
            augment=cfg.data.augment,
            repeat=20,
        )
        num_workers = cfg.data.num_workers
        loader = DataLoader(
            dataset,
            batch_size=cfg.data.batch_size,
            shuffle=True,
            generator=dl_generator,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(num_workers > 0),
            worker_init_fn=_worker_init_fn if num_workers > 0 else None,
            drop_last=(len(dataset) >= cfg.data.batch_size),
        )
    else:
        dataset = SyntheticSRDataset(
            num_samples=cfg.data.num_train_samples,
            lr_size=cfg.data.lr_patch_size,
            scale=cfg.model.scale,
            in_channels=cfg.model.in_channels,
            seed=cfg.train.seed,
        )
        loader = DataLoader(
            dataset,
            batch_size=cfg.data.batch_size,
            shuffle=True,
            generator=dl_generator,
        )

    model = EDSR(cfg.model).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.train.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg.train.lr_decay_steps,
        gamma=cfg.train.lr_decay_gamma,
    )
    criterion = nn.L1Loss()

    amp_enabled = cfg.train.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    metrics_path = output_dir / "metrics.jsonl"
    start_time = time.perf_counter()
    step = 0
    last_loss = float("nan")

    model.train()
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        data_iter = iter(loader)
        while step < cfg.train.max_steps:
            if (
                cfg.train.time_budget_s is not None
                and (time.perf_counter() - start_time) >= cfg.train.time_budget_s
            ):
                break

            try:
                lr_batch, hr_batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                lr_batch, hr_batch = next(data_iter)

            lr_batch = lr_batch.to(device, non_blocking=(device.type == "cuda"))
            hr_batch = hr_batch.to(device, non_blocking=(device.type == "cuda"))

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                pred = model(lr_batch)
                loss = criterion(pred, hr_batch)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step + 1}: {loss.item()}")

            if amp_enabled:
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()
            else:
                loss.backward()
                optimizer.step()
                scheduler.step()

            step += 1
            last_loss = float(loss.item())
            current_lr = float(optimizer.param_groups[0]["lr"])
            elapsed_s = time.perf_counter() - start_time

            record = {
                "step": step,
                "train_loss": round(last_loss, 6),
                "lr": current_lr,
                "elapsed_s": round(elapsed_s, 4),
            }
            metrics_file.write(json.dumps(record) + "\n")

            if (
                step == 1
                or step % cfg.train.log_every == 0
                or step == cfg.train.max_steps
            ):
                print(
                    f"step {step}/{cfg.train.max_steps} | "
                    f"loss={last_loss:.6f} | lr={current_lr:.2e} | elapsed={elapsed_s:.2f}s"
                )

    ckpt_path = output_dir / "model.safetensors"
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(ckpt_path))

    train_seconds = time.perf_counter() - start_time
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        if device.type == "cuda"
        else 0.0
    )

    summary: dict[str, Any] = {
        "steps": step,
        "final_loss": round(last_loss, 6),
        "device": str(device),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "train_seconds": round(train_seconds, 4),
        "checkpoint": str(ckpt_path),
    }

    print("--- train summary ---")
    for key, value in summary.items():
        print(f"{key}: {value}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EDSR model.")
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML config file.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_train(cfg)


if __name__ == "__main__":
    main()
