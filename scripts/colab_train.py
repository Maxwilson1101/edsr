"""Standard Colab CLI orchestration script for remote train -> eval runs."""

from __future__ import annotations

import argparse
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import AppConfig, load_config  # noqa: E402

BUNDLE_FILES = (
    "config.py",
    "model.py",
    "train.py",
    "eval.py",
    "scripts/restore_datasets.py",
)
REMOTE_DIR = "/content/edsr"
REMOTE_BUNDLE = "/content/edsr_bundle.tar.gz"
REMOTE_OUTPUTS_TAR = "/content/edsr_outputs.tar.gz"


def default_session_name() -> str:
    """Build a collision-free session name from the git branch (or dir) + 4-hex suffix."""
    label = REPO_ROOT.name
    proc = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0:
        branch = proc.stdout.strip()
        if branch and branch != "HEAD":
            label = branch

    sanitized = re.sub(r"[^a-z0-9-]+", "-", label.lower()).strip("-") or "run"
    suffix = secrets.token_hex(2)
    return f"edsr-{sanitized[:32]}-{suffix}"


def build_colab_cmd(
    auth: str | None,
    state_path: Path,
    *args: str,
) -> list[str]:
    """Build a colab CLI command with isolated --config state and optional --auth."""
    cmd = ["colab", "--config", str(state_path)]
    if auth is not None:
        cmd.extend(["--auth", auth])
    cmd.extend(args)
    return cmd


def run_cmd(cmd: list[str], *, input_text: str | None = None) -> None:
    """Execute a subprocess command and fail fast on non-zero exit."""
    print(f"[colab_train] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, input=input_text, text=True, check=True)


def create_code_bundle(bundle_path: Path, config_path: Path) -> None:
    """Pack root source files and selected config as config.yaml into a tarball."""
    with tarfile.open(bundle_path, "w:gz") as tar:
        for rel_name in BUNDLE_FILES:
            src = REPO_ROOT / rel_name
            if not src.is_file():
                raise FileNotFoundError(f"Required source file missing: {src}")
            tar.add(src, arcname=rel_name)
        tar.add(config_path, arcname="config.yaml")


def build_remote_driver(cfg: AppConfig) -> str:
    """Return remote Python script that unpacks code, prepares data, runs train+eval, and tars outputs."""
    commands: list[list[str]] = []
    if cfg.data.dataset == "div2k":
        commands.append(
            [
                "scripts/restore_datasets.py",
                "--data-root",
                cfg.data.data_dir,
                "--scales",
                str(cfg.model.scale),
            ]
        )
    commands.append(["train.py", "--config", "config.yaml"])
    commands.append(["eval.py", "--config", "config.yaml"])

    return f"""\
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

remote_dir = Path({REMOTE_DIR!r})
remote_dir.mkdir(parents=True, exist_ok=True)

out_dir = remote_dir / {cfg.output_dir!r}
if out_dir.exists():
    shutil.rmtree(out_dir)

with tarfile.open({REMOTE_BUNDLE!r}, "r:gz") as tar:
    tar.extractall(remote_dir, filter="data")

for cmd_args in {commands!r}:
    print(f"=== Running {{' '.join(cmd_args)}} ===", flush=True)
    with subprocess.Popen(
        [sys.executable, "-u", *cmd_args],
        cwd=remote_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        returncode = proc.wait()
    if returncode != 0:
        raise SystemExit(returncode)

if not out_dir.is_dir():
    raise FileNotFoundError(f"Expected remote output directory missing: {{out_dir}}")

with tarfile.open({REMOTE_OUTPUTS_TAR!r}, "w:gz") as tar:
    for item in sorted(out_dir.iterdir()):
        tar.add(item, arcname=item.name)
print(f"Packed remote outputs to {REMOTE_OUTPUTS_TAR}", flush=True)
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run config-driven train.py and eval.py on a Colab VM via colab CLI."
    )
    parser.add_argument(
        "-s",
        "--session",
        default=None,
        help="Colab session name (default: edsr-<branch>-<4hex>).",
    )
    parser.add_argument(
        "--gpu",
        default="T4",
        help="GPU type for colab new (T4, L4, A100, H100, or 'none' for CPU).",
    )
    parser.add_argument(
        "--auth",
        choices=("oauth2", "adc"),
        default=None,
        help="Optional colab CLI auth strategy.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML config file (default: config.yaml).",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep the Colab VM running after completion instead of calling colab stop.",
    )
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    # Fail fast locally if config is invalid before allocating a billable VM.
    cfg = load_config(config_path)
    requirements_path = REPO_ROOT / "requirements.txt"
    session = args.session or default_session_name()

    new_args = ["new", "-s", session]
    if args.gpu.lower() != "none":
        new_args.extend(["--gpu", args.gpu])

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        state_path = (
            Path(tempfile.gettempdir()) / f"colab-{session}.json"
            if args.keep
            else tmp_path / "sessions.json"
        )

        session_created = False
        try:
            run_cmd(build_colab_cmd(args.auth, state_path, *new_args))
            session_created = True

            run_cmd(
                build_colab_cmd(
                    args.auth,
                    state_path,
                    "install",
                    "-s",
                    session,
                    "-r",
                    str(requirements_path),
                )
            )

            local_bundle = tmp_path / "edsr_bundle.tar.gz"
            create_code_bundle(local_bundle, config_path)

            run_cmd(
                build_colab_cmd(
                    args.auth,
                    state_path,
                    "upload",
                    "-s",
                    session,
                    str(local_bundle),
                    REMOTE_BUNDLE,
                )
            )

            driver_code = build_remote_driver(cfg)
            run_cmd(
                build_colab_cmd(
                    args.auth,
                    state_path,
                    "exec",
                    "-s",
                    session,
                    "--timeout",
                    "0",
                ),
                input_text=driver_code,
            )

            local_outputs_tar = tmp_path / "edsr_outputs.tar.gz"
            run_cmd(
                build_colab_cmd(
                    args.auth,
                    state_path,
                    "download",
                    "-s",
                    session,
                    REMOTE_OUTPUTS_TAR,
                    str(local_outputs_tar),
                )
            )

            local_output_dir = REPO_ROOT / cfg.output_dir
            if local_output_dir.exists():
                shutil.rmtree(local_output_dir)
            local_output_dir.mkdir(parents=True, exist_ok=True)
            with tarfile.open(local_outputs_tar, "r:gz") as tar:
                tar.extractall(local_output_dir, filter="data")

            print(f"[colab_train] Synced outputs to {local_output_dir}", flush=True)
            if args.keep:
                print(
                    f"[colab_train] Session kept alive. Stop later with: "
                    f"colab --config {state_path} stop -s {session}",
                    flush=True,
                )
        finally:
            if session_created and not args.keep:
                try:
                    run_cmd(
                        build_colab_cmd(args.auth, state_path, "stop", "-s", session)
                    )
                except subprocess.CalledProcessError as exc:
                    print(
                        f"[colab_train] WARNING: failed to stop session {session}: {exc}",
                        file=sys.stderr,
                    )


if __name__ == "__main__":
    main()
