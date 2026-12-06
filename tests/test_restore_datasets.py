"""Smoke tests for scripts/restore_datasets.py single-pass streaming restore."""

from __future__ import annotations

import hashlib
import json
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from scripts.restore_datasets import (
    MANIFEST_SCHEMA_VERSION,
    RestoreError,
    restore_datasets,
)
from scripts.restore_datasets import (
    main as restore_cli_main,
)


def _build_tar(base_dir: Path, rel_paths: list[Path], dst_tar: Path) -> tuple[int, str]:
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst_tar, "w", format=tarfile.PAX_FORMAT) as tf:
        for rel in sorted(rel_paths, key=lambda p: p.as_posix()):
            tf.add(base_dir / rel, arcname=rel.as_posix(), recursive=False)
    raw = dst_tar.read_bytes()
    return len(raw), hashlib.sha256(raw).hexdigest()


def _create_mock_packaged_dir(tmp_path: Path, *, seed: int = 0) -> tuple[Path, Path]:
    """Create a synthetic train/valid/test source tree and matching packaged dir."""
    src_root = tmp_path / f"clean_{seed}"
    rng = np.random.default_rng(seed)

    def _save_npy(rel: str, h: int, w: int) -> Path:
        p = src_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        np.save(p, rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))
        return Path(rel)

    train_hr = [_save_npy(f"train/hr/div2k_{i:04d}.npy", 16, 16) for i in (1, 2)]
    train_x2 = [_save_npy(f"train/lr/x2/div2k_{i:04d}.npy", 8, 8) for i in (1, 2)]
    train_x4 = [_save_npy(f"train/lr/x4/div2k_{i:04d}.npy", 4, 4) for i in (1, 2)]

    valid_files = [
        _save_npy("valid/hr/div2k_0801.npy", 16, 16),
        _save_npy("valid/lr/x2/div2k_0801.npy", 8, 8),
        _save_npy("valid/lr/x4/div2k_0801.npy", 4, 4),
    ]
    test_files = [
        _save_npy("test/set5/hr/baby.npy", 16, 16),
        _save_npy("test/set5/lr/x2/baby.npy", 8, 8),
        _save_npy("test/set5/lr/x4/baby.npy", 4, 4),
    ]

    pkg_dir = tmp_path / f"packaged_{seed}"
    specs: list[tuple[str, str, list[Path], dict[str, int], list[int]]] = [
        ("train_hr", "train_hr_npy.tar", train_hr, {"train/hr": 2}, [2, 4]),
        ("train_lr_x2", "train_lr_x2_npy.tar", train_x2, {"train/lr/x2": 2}, [2]),
        ("train_lr_x4", "train_lr_x4_npy.tar", train_x4, {"train/lr/x4": 2}, [4]),
        (
            "valid",
            "valid_npy.tar",
            valid_files,
            {"valid/hr": 1, "valid/lr/x2": 1, "valid/lr/x4": 1},
            [2, 4],
        ),
        (
            "test",
            "test_npy.tar",
            test_files,
            {"test/set5/hr": 1, "test/set5/lr/x2": 1, "test/set5/lr/x4": 1},
            [2, 4],
        ),
    ]

    archives: dict[str, Any] = {}
    for comp, filename, paths, req_dirs, scales in specs:
        size_bytes, sha256_hex = _build_tar(src_root, paths, pkg_dir / filename)
        archives[comp] = {
            "component": comp,
            "filename": filename,
            "size_bytes": size_bytes,
            "sha256": sha256_hex,
            "required_dirs": req_dirs,
            "scales": scales,
            "format": "npy",
            "file_count": len(paths),
        }

    manifest = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "created_at_utc": "2026-12-06T00:00:00Z",
        "format": "npy",
        "scales": [2, 4],
        "test_suites": ["set5"],
        "archives": archives,
    }
    (pkg_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return src_root, pkg_dir


@pytest.mark.smoke
def test_restore_streaming_cached_noop_and_incremental_scale(tmp_path: Path) -> None:
    src_root, pkg_dir = _create_mock_packaged_dir(tmp_path, seed=1)
    ssd_root = tmp_path / "ssd"

    # First run restores train_hr, train_lr_x2, valid, and test.
    r1 = restore_datasets(pkg_dir, ssd_root, scales=(2,))
    assert {i.component: i.status for i in r1.items} == {
        "train_hr": "restored",
        "train_lr_x2": "restored",
        "valid": "restored",
        "test": "restored",
    }
    assert np.array_equal(
        np.load(src_root / "train" / "hr" / "div2k_0001.npy"),
        np.load(ssd_root / "train" / "hr" / "div2k_0001.npy"),
    )
    assert np.array_equal(
        np.load(src_root / "test" / "set5" / "hr" / "baby.npy"),
        np.load(ssd_root / "test" / "set5" / "hr" / "baby.npy"),
    )

    # Re-running on an initialized SSD is a < 1s zero-byte no-op.
    t0 = time.perf_counter()
    r2 = restore_datasets(pkg_dir, ssd_root, scales=(2,))
    assert time.perf_counter() - t0 < 1.0
    assert all(i.status == "cached" for i in r2.items)
    assert all(i.bytes_read == 0 for i in r2.items)

    # Incremental scale hydration reuses cached train_hr/x2/valid/test and streams only x4.
    r3 = restore_datasets(pkg_dir, ssd_root, scales=(2, 4))
    assert {i.component: i.status for i in r3.items} == {
        "train_hr": "cached",
        "train_lr_x2": "cached",
        "train_lr_x4": "restored",
        "valid": "cached",
        "test": "cached",
    }


@pytest.mark.smoke
def test_restore_invalidates_stale_cache_when_manifest_updates(tmp_path: Path) -> None:
    _, pkg_v1 = _create_mock_packaged_dir(tmp_path, seed=10)
    src_v2, pkg_v2 = _create_mock_packaged_dir(tmp_path, seed=20)
    ssd_root = tmp_path / "ssd"

    restore_datasets(pkg_v1, ssd_root, splits=("valid",), scales=(2,))
    r2 = restore_datasets(pkg_v2, ssd_root, splits=("valid",), scales=(2,))
    assert len(r2.items) == 1
    assert r2.items[0].status == "restored"
    assert np.array_equal(
        np.load(src_v2 / "valid" / "hr" / "div2k_0801.npy"),
        np.load(ssd_root / "valid" / "hr" / "div2k_0801.npy"),
    )


@pytest.mark.smoke
def test_restore_detects_tampered_archive_and_cleans_up(tmp_path: Path) -> None:
    _, pkg_dir = _create_mock_packaged_dir(tmp_path, seed=3)
    tar_path = pkg_dir / "train_lr_x2_npy.tar"
    raw = bytearray(tar_path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    tar_path.write_bytes(bytes(raw))

    ssd_root = tmp_path / "ssd_bad"
    with pytest.raises(RestoreError, match="SHA-256 mismatch"):
        restore_datasets(pkg_dir, ssd_root, splits=("train",), scales=(2,))

    assert not (ssd_root / "train" / "lr" / "x2").exists()


@pytest.mark.smoke
def test_restore_cli_json_stdout_clean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, pkg_dir = _create_mock_packaged_dir(tmp_path, seed=5)
    ssd_root = tmp_path / "ssd_cli"

    restore_cli_main(
        [
            "--source-dir",
            str(pkg_dir),
            "--data-root",
            str(ssd_root),
            "--splits",
            "valid",
            "test",
            "--scales",
            "2",
            "--json",
        ]
    )
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["data_root"] == str(ssd_root)
    assert [i["component"] for i in payload["items"]] == ["valid", "test"]
    assert all(i["status"] == "restored" for i in payload["items"])
