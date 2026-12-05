# EDSR AutoResearch Agent Workflow

This repository follows a minimalist, Karpathy AutoResearch-inspired workflow for iterating on EDSR super-resolution models using local CPU pre-flight checks and remote Google Colab GPU runs via `colab` CLI.

## 1. Repository Layout & Edit Boundaries

Maintain a strict boundary between the read-only evaluation harness and the editable experiment files so results remain comparable across branches.

### Editable Per Experiment
- `model.py`: Model architecture, blocks, activations, attention, upsampling.
- `train.py`: Loss functions, optimizer, LR schedule, training loop, augmentation, EMA.
- `config.yaml`: Hyperparameters and runtime settings (validated strictly by `config.py`).

### Read-Only Benchmark & Infrastructure (Do Not Modify During Experiments)
- `eval.py`: Fixed evaluation split, metric definitions, runtime benchmark, and visual comparison generator.
- `config.py`: Strict Pydantic v2 schema (`extra="forbid"`, `strict=True`, `frozen=True`) and explicit device validation (`cpu` | `cuda` | `mps`, never `auto`).
- `scripts/colab_train.py`: Standard Colab CLI runner (session isolation, sync, execution, teardown).
- `tests/`: Local pre-flight config and smoke test suite.

> Only modify read-only files in dedicated infrastructure commits, never inside a model experiment run.

## 2. Core Engineering Rules

- **Single source of truth**: `train.py` and `eval.py` must be driven exclusively by `config.yaml` (`--config <path>`). Do not add CLI flags that silently override config fields.
- **Explicit device**: Always specify `device` explicitly (`cpu`, `cuda`, or `mps`) in config; fail fast if the requested accelerator is unavailable.
- **One branch = one run**: Each experiment lives on its own branch (e.g., `exp/<short-idea>`) in an isolated worktree under `.agents/worktrees/<short-idea>` for clean parallel execution.
- **One Colab run = one background task**: Launch each `scripts/colab_train.py` run as its own background task without polling.
- **Flat single-run `outputs/`**: `outputs/` is gitignored and carries no model-name or run-id nesting and no config snapshot:
  - `outputs/model.safetensors`: Trained model weights.
  - `outputs/metrics.jsonl`: Per-step training metrics (`step`, `train_loss`, `lr`, `elapsed_s`).
  - `outputs/eval.json`: Structured evaluation summary.
  - `outputs/visual_compare.png`: Side-by-side visual comparison grid (when enabled in `eval.py`).
- **Lightweight Colab dependencies**: Keep `requirements.txt` minimal (reusing Colab's preinstalled PyTorch). Never install `pytest`, `ruff`, or `ty` on Colab VMs.

## 3. Target Metrics & Decision Criteria

Start from the EDSR origin baseline and optimize four metrics jointly:

1. **PSNR** (`val_psnr`, dB, higher is better)
2. **SSIM** (`val_ssim`, 0-1, higher is better)
3. **Runtime** (`infer_ms` and `train_seconds`, lower is better; measured on CUDA with warmup and `torch.cuda.synchronize()`)
4. **Visual Comparison** (`visual_compare.png`: fixed validation crops showing Bicubic, Candidate, Ground Truth, and error map)

### Keep / Discard Rule
- Compare each run against the current champion branch under the same compute/time budget (`time_budget_s` or `max_steps`).
- **Keep** if the run improves target quality/runtime without unacceptable regression on the other metrics (Pareto improvement or improvement within the active runtime guardrail) and passes visual sanity checks without artifacts.
- **Discard** if metrics regress, stay flat with added complexity, or fail visual sanity checks.
- **Crash** if training/eval errors, produces non-finite loss, or hits OOM.

## 4. Standard Experiment Loop

Repeat the following cycle from the current champion branch:

1. **Hypothesize**: Read the shared untracked `results.tsv` ledger and current champion code. Form one focused, attributable hypothesis.
2. **Branch / Worktree**: Create a new branch `exp/<short-idea>` (or `git worktree add`) from the current champion.
3. **Implement**: Edit only `model.py`, `train.py`, and/or `config.yaml`. Commit the change on the experiment branch.
4. **Local Pre-Flight Gate (Mandatory)**: Run all local checks before allocating any Colab VM:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run ty check
   uv run pytest -m smoke
   ```
   Do not launch Colab if any local check fails.
5. **Remote Colab Run**: Execute training and evaluation on Colab via the standard runner:
   ```bash
   uv run python scripts/colab_train.py --gpu L4
   ```
   - `colab_train.py` automatically isolates the session name (`edsr-<branch>-<4hex>`) and `colab --config` state file for safe parallel worktree execution, syncs `outputs/` back locally, and stops the VM in a `finally` block.
   - Never leave idle Colab VMs running; verify with `colab sessions` if interrupted.
6. **Evaluate & Record**: Inspect `outputs/eval.json` (and `outputs/visual_compare.png` when present) and append one row to the shared untracked `results.tsv`:
   ```text
   branch	parent	commit	val_psnr	val_ssim	infer_ms	train_seconds	peak_vram_mb	status	notes
   ```
7. **Promote or Clean Up**:
   - If `status=keep`, promote this branch as the new champion for subsequent experiments.
   - If `status=discard` or `crash`, keep the `results.tsv` entry for history, remove any temporary worktree, and branch the next experiment from the champion.
