"""Download and extract official ETH Zurich DIV2K dataset archives."""

from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K"
EXPECTED_COUNTS = {"train": 800, "valid": 100}


def _expected_dir(data_dir: Path, split: str, kind: str, scale: int) -> Path:
    if kind == "hr":
        return data_dir / f"DIV2K_{split}_HR"
    return data_dir / f"DIV2K_{split}_LR_bicubic" / f"X{scale}"


def _archive_name(split: str, kind: str, scale: int) -> str:
    if kind == "hr":
        return f"DIV2K_{split}_HR.zip"
    return f"DIV2K_{split}_LR_bicubic_X{scale}.zip"


def _is_extracted(target_dir: Path, expected_count: int) -> bool:
    if not target_dir.is_dir():
        return False
    return sum(1 for _ in target_dir.glob("*.png")) >= expected_count


def _download_file(url: str, dst: Path) -> None:
    print(f"[download_div2k] Downloading {url} -> {dst}", flush=True)
    last_pct = -10

    def _report(block_num: int, block_size: int, total_size: int) -> None:
        nonlocal last_pct
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        pct = min(100, int(downloaded * 100 / total_size))
        if pct >= last_pct + 10:
            mb_done = downloaded / (1024 * 1024)
            mb_total = total_size / (1024 * 1024)
            print(
                f"[download_div2k]   {dst.name}: {pct}% ({mb_done:.1f}/{mb_total:.1f} MB)",
                flush=True,
            )
            last_pct = pct

    tmp_dst = dst.with_suffix(dst.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp_dst, reporthook=_report)
        tmp_dst.replace(dst)
    except Exception:
        if tmp_dst.exists():
            tmp_dst.unlink()
        raise


def _extract_zip(zip_path: Path, data_dir: Path) -> None:
    print(f"[download_div2k] Extracting {zip_path.name} -> {data_dir}", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)


def download_div2k(
    data_dir: Path,
    scale: int,
    splits: tuple[str, ...] = ("train", "valid"),
    *,
    keep_zip: bool = False,
) -> None:
    """Download and extract DIV2K HR and bicubic LR archives for the requested scale."""
    if scale not in (2, 3, 4):
        raise ValueError(f"Unsupported DIV2K scale: {scale}. Expected 2, 3, or 4.")

    data_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        if split not in EXPECTED_COUNTS:
            raise ValueError(
                f"Unsupported split: {split}. Expected 'train' or 'valid'."
            )
        expected_count = EXPECTED_COUNTS[split]
        for kind in ("hr", "lr"):
            target_dir = _expected_dir(data_dir, split, kind, scale)
            if _is_extracted(target_dir, expected_count):
                print(
                    f"[download_div2k] Already present: {target_dir} ({expected_count} images)",
                    flush=True,
                )
                continue

            archive = _archive_name(split, kind, scale)
            zip_path = data_dir / archive
            url = f"{BASE_URL}/{archive}"
            if not zip_path.is_file():
                _download_file(url, zip_path)
            _extract_zip(zip_path, data_dir)
            if not keep_zip and zip_path.is_file():
                zip_path.unlink()

            if not _is_extracted(target_dir, expected_count):
                found = sum(1 for _ in target_dir.glob("*.png"))
                raise RuntimeError(
                    f"Expected at least {expected_count} PNGs in {target_dir}, found {found}."
                )
            print(f"[download_div2k] Ready: {target_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download official DIV2K HR and bicubic LR datasets."
    )
    parser.add_argument(
        "--data-dir",
        default="data/div2k",
        help="Destination directory for DIV2K dataset (default: data/div2k).",
    )
    parser.add_argument(
        "--scale",
        type=int,
        choices=(2, 3, 4),
        default=2,
        help="Bicubic downscaling factor to download (default: 2).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "valid"),
        default=("train", "valid"),
        help="Dataset splits to download (default: train valid).",
    )
    parser.add_argument(
        "--keep-zip",
        action="store_true",
        help="Keep downloaded .zip archives after extraction.",
    )
    args = parser.parse_args()
    download_div2k(
        Path(args.data_dir),
        scale=args.scale,
        splits=tuple(args.splits),
        keep_zip=args.keep_zip,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
