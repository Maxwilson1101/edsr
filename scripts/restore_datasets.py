"""Restore packaged train/valid/test dataset archives onto fast local SSD.

Uses only the Python standard library so it can run on a fresh Colab VM before
installing third-party packages:
1. Tier 1 (cached): Verifies `<data_root>/.manifest_state.json` and exact file
   counts (< 1s no-op; auto-invalidates if `manifest.json` SHA-256 changes).
2. Tier 2 (stream): Single-pass sequential streaming extraction from a mounted
   Google Drive or local archive directory with on-the-fly SHA-256 verification
   and automatic cleanup on mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, BinaryIO, Literal, cast

MANIFEST_SCHEMA_VERSION = 1
STATE_FILENAME = ".manifest_state.json"
VALID_SCALES = (2, 3, 4)
VALID_SPLITS = ("train", "valid", "test")

RestoreStatus = Literal["cached", "restored"]


class RestoreError(Exception):
    """Raised when manifest validation or archive restoration fails."""


@dataclass(frozen=True, slots=True)
class ArchiveEntry:
    """Single archive specification parsed from manifest.json v1."""

    component: str
    filename: str
    size_bytes: int
    sha256: str
    required_dirs: dict[str, int]
    scales: tuple[int, ...]
    fmt: str
    file_count: int
    extract_subdir: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArchiveEntry:
        try:
            required_dirs = {
                str(k): int(v) for k, v in dict(data["required_dirs"]).items()
            }
            return cls(
                component=str(data["component"]),
                filename=str(data["filename"]),
                size_bytes=int(data["size_bytes"]),
                sha256=str(data["sha256"]).lower(),
                required_dirs=required_dirs,
                scales=tuple(int(s) for s in data["scales"]),
                fmt=str(data["format"]),
                file_count=int(data["file_count"]),
                extract_subdir=str(data.get("extract_subdir", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RestoreError(f"Invalid archive entry in manifest: {exc}") from exc


@dataclass(frozen=True, slots=True)
class RestoreItemResult:
    """Per-component restore telemetry."""

    component: str
    status: RestoreStatus
    elapsed_s: float
    bytes_read: int


@dataclass(frozen=True, slots=True)
class RestoreReport:
    """Structured report returned by `restore_datasets`."""

    data_root: str
    source_dir: str
    items: tuple[RestoreItemResult, ...]
    total_elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_root": self.data_root,
            "source_dir": self.source_dir,
            "total_elapsed_s": round(self.total_elapsed_s, 4),
            "items": [
                {
                    "component": item.component,
                    "status": item.status,
                    "elapsed_s": round(item.elapsed_s, 4),
                    "bytes_read": item.bytes_read,
                }
                for item in self.items
            ],
        }


class _HashingReader:
    """Single-pass reader that computes SHA-256 while tarfile streams sequentially."""

    def __init__(
        self,
        stream: BinaryIO,
        *,
        total_bytes: int | None = None,
        label: str = "",
        progress_step_bytes: int = 512 * 1024 * 1024,
    ) -> None:
        self._stream = stream
        self._digest = hashlib.sha256()
        self.bytes_read = 0
        self._total_bytes = total_bytes
        self._label = label
        self._start = time.perf_counter()
        self._progress_step = progress_step_bytes
        self._next_report = progress_step_bytes

    def read(self, size: int = -1) -> bytes:
        chunk = self._stream.read(size)
        if chunk:
            self._digest.update(chunk)
            self.bytes_read += len(chunk)
            if self._label and self.bytes_read >= self._next_report:
                elapsed = max(1e-6, time.perf_counter() - self._start)
                mib_done = self.bytes_read / (1024 * 1024)
                mib_s = mib_done / elapsed
                if self._total_bytes and self._total_bytes > 0:
                    pct = min(100.0, self.bytes_read * 100.0 / self._total_bytes)
                    print(
                        f"[restore]   {self._label}: {pct:.0f}% "
                        f"({mib_done:.0f} MiB, {mib_s:.1f} MiB/s)",
                        file=sys.stderr,
                        flush=True,
                    )
                self._next_report += self._progress_step
        return chunk

    def drain(self, chunk_size: int = 1024 * 1024) -> None:
        """Read trailing tar EOF padding blocks so SHA-256 covers the entire file."""
        while self.read(chunk_size):
            pass

    @property
    def hexdigest(self) -> str:
        return self._digest.hexdigest()


def load_manifest_archives(manifest_path: Path) -> dict[str, ArchiveEntry]:
    """Load and validate archive entries from a schema-v1 manifest.json."""
    if not manifest_path.is_file():
        raise RestoreError(f"Manifest not found: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RestoreError(f"Failed to parse manifest {manifest_path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise RestoreError(f"Expected JSON object in {manifest_path}")

    version = raw.get("schema_version")
    if version != MANIFEST_SCHEMA_VERSION:
        raise RestoreError(
            f"Unsupported manifest schema_version={version}; "
            f"expected {MANIFEST_SCHEMA_VERSION}."
        )

    raw_archives = raw.get("archives")
    if not isinstance(raw_archives, dict):
        raise RestoreError(f"Manifest 'archives' must be an object in {manifest_path}")

    return {
        str(key): ArchiveEntry.from_dict(dict(val)) for key, val in raw_archives.items()
    }


def _load_local_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {"schema_version": MANIFEST_SCHEMA_VERSION, "components": {}}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if (
            isinstance(raw, dict)
            and raw.get("schema_version") == MANIFEST_SCHEMA_VERSION
            and isinstance(raw.get("components"), dict)
        ):
            return raw
    except (OSError, json.JSONDecodeError):
        pass
    return {"schema_version": MANIFEST_SCHEMA_VERSION, "components": {}}


def _save_local_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_name(state_path.name + ".tmp")
    tmp_path.write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(state_path)


def _count_regular_files(directory: Path) -> int:
    if not directory.is_dir():
        return -1
    count = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file():
                count += 1
    return count


def _verify_required_dirs(base_dir: Path, required_dirs: dict[str, int]) -> bool:
    for rel_dir, expected_count in required_dirs.items():
        if _count_regular_files(base_dir / rel_dir) != expected_count:
            return False
    return True


def _resolve_components(
    *,
    splits: Iterable[str],
    scales: Iterable[int],
) -> list[str]:
    norm_splits: list[str] = []
    for split in splits:
        s = split.strip().lower()
        if s not in VALID_SPLITS:
            raise ValueError(f"Unsupported split '{split}'. Expected {VALID_SPLITS}.")
        if s not in norm_splits:
            norm_splits.append(s)
    if not norm_splits:
        raise ValueError("At least one split (train, valid, test) must be requested.")

    norm_scales = sorted(set(scales))
    if not norm_scales:
        raise ValueError("At least one scale factor (2, 3, or 4) must be requested.")
    for scale in norm_scales:
        if scale not in VALID_SCALES:
            raise ValueError(f"Unsupported scale {scale}. Expected {VALID_SCALES}.")

    components: list[str] = []
    if "train" in norm_splits:
        components.append("train_hr")
        for scale in norm_scales:
            components.append(f"train_lr_x{scale}")
    if "valid" in norm_splits:
        components.append("valid")
    if "test" in norm_splits:
        components.append("test")
    return components


def _extract_root(data_root: Path, extract_subdir: str) -> Path:
    return data_root / extract_subdir if extract_subdir else data_root


def _is_component_cached(
    data_root: Path,
    component: str,
    state: dict[str, Any],
    manifest_entry: ArchiveEntry | None,
) -> bool:
    record = state.get("components", {}).get(component)
    if not isinstance(record, dict):
        return False

    if manifest_entry is not None and record.get("sha256") != manifest_entry.sha256:
        return False

    extract_subdir = str(record.get("extract_subdir", ""))
    required_dirs = record.get("required_dirs")
    if not isinstance(required_dirs, dict) or not required_dirs:
        return False

    typed_dirs = {str(k): int(v) for k, v in required_dirs.items()}
    return _verify_required_dirs(_extract_root(data_root, extract_subdir), typed_dirs)


def _cleanup_component_dirs(base_dir: Path, required_dirs: dict[str, int]) -> None:
    for rel_dir in required_dirs:
        target = base_dir / rel_dir
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)


def _stream_extract_archive(
    data_root: Path,
    source_dir: Path,
    entry: ArchiveEntry,
    *,
    verify_sha256: bool,
) -> tuple[int, float]:
    archive_path = source_dir / entry.filename
    if not archive_path.is_file():
        raise RestoreError(f"Archive not found for '{entry.component}': {archive_path}")

    actual_size = archive_path.stat().st_size
    if actual_size != entry.size_bytes:
        raise RestoreError(
            f"Archive size mismatch for {entry.filename}: "
            f"got {actual_size}, expected {entry.size_bytes}"
        )

    target_root = _extract_root(data_root, entry.extract_subdir)
    target_root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    print(
        f"[restore] Streaming {archive_path} -> {target_root} "
        f"({entry.size_bytes / (1024 * 1024):.1f} MiB)",
        file=sys.stderr,
        flush=True,
    )

    try:
        with archive_path.open("rb") as raw_fh:
            reader = _HashingReader(
                raw_fh, total_bytes=entry.size_bytes, label=entry.filename
            )
            with tarfile.open(
                fileobj=cast(IO[bytes], reader),
                mode="r|",
            ) as tf:
                tf.extractall(target_root, filter="data")
            reader.drain()

        if reader.bytes_read != entry.size_bytes:
            raise RestoreError(
                f"Stream read mismatch for {entry.filename}: "
                f"read {reader.bytes_read}, expected {entry.size_bytes}"
            )
        if verify_sha256 and reader.hexdigest != entry.sha256:
            raise RestoreError(
                f"SHA-256 mismatch while restoring {entry.filename}: "
                f"got {reader.hexdigest}, expected {entry.sha256}"
            )
        if not _verify_required_dirs(target_root, entry.required_dirs):
            raise RestoreError(
                f"Extracted file count check failed for '{entry.component}' "
                f"under {target_root}"
            )
    except Exception:
        _cleanup_component_dirs(target_root, entry.required_dirs)
        raise

    elapsed = time.perf_counter() - start
    mib_s = (reader.bytes_read / (1024 * 1024)) / max(1e-6, elapsed)
    print(
        f"[restore] Verified {entry.component} in {elapsed:.2f}s ({mib_s:.1f} MiB/s)",
        file=sys.stderr,
        flush=True,
    )
    return reader.bytes_read, elapsed


def restore_datasets(
    source_dir: Path,
    data_root: Path,
    *,
    scales: Sequence[int] = (2,),
    splits: Sequence[str] = VALID_SPLITS,
    verify_sha256: bool = True,
) -> RestoreReport:
    """Restore requested train/valid/test components from source_dir into data_root."""
    overall_start = time.perf_counter()
    components = _resolve_components(splits=splits, scales=scales)

    state_path = data_root / STATE_FILENAME
    state = _load_local_state(state_path)

    manifest_path = source_dir / "manifest.json"
    archives: dict[str, ArchiveEntry] | None = (
        load_manifest_archives(manifest_path) if manifest_path.is_file() else None
    )

    items: list[RestoreItemResult] = []
    for comp in components:
        entry = archives.get(comp) if archives is not None else None

        t0 = time.perf_counter()
        if _is_component_cached(data_root, comp, state, entry):
            elapsed = time.perf_counter() - t0
            print(
                f"[restore] Cached ({elapsed * 1000:.1f} ms): {comp}",
                file=sys.stderr,
                flush=True,
            )
            items.append(
                RestoreItemResult(
                    component=comp,
                    status="cached",
                    elapsed_s=elapsed,
                    bytes_read=0,
                )
            )
            continue

        if archives is None:
            raise RestoreError(
                f"Component '{comp}' is not cached in {data_root} and manifest was "
                f"not found at {manifest_path}. Mount Google Drive or pass --source-dir."
            )
        if entry is None:
            available = ", ".join(sorted(archives))
            raise RestoreError(
                f"Component '{comp}' is not present in {manifest_path} "
                f"(available: {available})."
            )

        bytes_read, elapsed = _stream_extract_archive(
            data_root,
            source_dir,
            entry,
            verify_sha256=verify_sha256,
        )
        state["components"][comp] = {
            "filename": entry.filename,
            "sha256": entry.sha256,
            "size_bytes": entry.size_bytes,
            "extract_subdir": entry.extract_subdir,
            "required_dirs": dict(entry.required_dirs),
        }
        _save_local_state(state_path, state)
        items.append(
            RestoreItemResult(
                component=comp,
                status="restored",
                elapsed_s=elapsed,
                bytes_read=bytes_read,
            )
        )

    total_elapsed = time.perf_counter() - overall_start
    return RestoreReport(
        data_root=str(data_root),
        source_dir=str(source_dir),
        items=tuple(items),
        total_elapsed_s=total_elapsed,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Restore verified train/valid/test dataset .tar archives onto local SSD."
        )
    )
    parser.add_argument(
        "--source-dir",
        "--drive-dir",
        dest="source_dir",
        default="/content/drive/MyDrive/edsr_data",
        help=(
            "Directory containing manifest.json and packaged .tar archives "
            "(default: /content/drive/MyDrive/edsr_data)."
        ),
    )
    parser.add_argument(
        "--data-root",
        default="/content/shared/data",
        help="Destination root on fast local SSD (default: /content/shared/data).",
    )
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        choices=VALID_SCALES,
        default=[2],
        help="Training LR scale factor(s) to restore (default: 2).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=VALID_SPLITS,
        default=list(VALID_SPLITS),
        help="Dataset splits to restore (default: train valid test).",
    )
    parser.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Skip SHA-256 verification (still checks byte size and file counts).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON restore report on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        report = restore_datasets(
            Path(args.source_dir),
            Path(args.data_root),
            scales=args.scales,
            splits=args.splits,
            verify_sha256=not args.no_verify_sha256,
        )
    except (RestoreError, ValueError) as exc:
        print(f"[restore] ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2), flush=True)
    else:
        restored_n = sum(1 for item in report.items if item.status == "restored")
        cached_n = sum(1 for item in report.items if item.status == "cached")
        print(
            f"[restore] Done in {report.total_elapsed_s:.2f}s -> {report.data_root} "
            f"(restored={restored_n}, cached={cached_n})",
            flush=True,
        )


if __name__ == "__main__":
    main()
