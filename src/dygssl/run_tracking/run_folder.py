"""Create run folders and write their files: config.yaml, run_info.json, metrics.json."""

import json
import os
import platform
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

RUN_TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M-%S"


def create_run_folder(
    runs_root: Path,
    experiment_name: str,
    dataset: str,
    backbone: str,
    ssl_objective: str,
    seed: int,
) -> Path:
    """Create a new, empty run folder with its plots/ and checkpoints/ subfolders.

    The folder is `<runs_root>/<experiment_name>/<timestamp>_<dataset>_<backbone>_
    <ssl_objective>_seed<seed>/` (see docs/contributing.md, A.6).

    Args:
        runs_root: Root of all runs (RUNS_ROOT).
        experiment_name: Name grouping related runs.
        dataset: Dataset registry name.
        backbone: Backbone registry name.
        ssl_objective: SSL objective registry name.
        seed: Random seed of the run.

    Returns:
        Path of the created run folder.

    Raises:
        FileExistsError: If the folder already exists (runs are never overwritten).
    """
    timestamp = datetime.now().strftime(RUN_TIMESTAMP_FORMAT)
    run_name = f"{timestamp}_{dataset}_{backbone}_{ssl_objective}_seed{seed}"
    run_folder = Path(runs_root) / experiment_name / run_name
    run_folder.parent.mkdir(parents=True, exist_ok=True)
    run_folder.mkdir(exist_ok=False)
    (run_folder / "plots").mkdir()
    (run_folder / "checkpoints").mkdir()
    return run_folder


def save_resolved_config(run_folder: Path, config: DictConfig) -> None:
    """Write the fully resolved Hydra config to `run_folder/config.yaml`.

    Args:
        run_folder: Run folder created by `create_run_folder`.
        config: Hydra config; interpolations are resolved before writing.
    """
    OmegaConf.save(config, Path(run_folder) / "config.yaml", resolve=True)


def save_run_info(
    run_folder: Path,
    start_time: datetime,
    end_time: datetime,
    extra_info: dict[str, Any] | None = None,
) -> None:
    """Write `run_folder/run_info.json`: code version, timing, machine and library versions.

    Args:
        run_folder: Run folder created by `create_run_folder`.
        start_time: When the run started.
        end_time: When the run ended.
        extra_info: Additional entries, e.g. {"pretraining_run": "<path>"} for evaluations.
    """
    run_info = {
        "git_commit": _run_git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_run_git(["status", "--porcelain"])),
        "start_time": start_time.isoformat(),
        "end_time": end_time.isoformat(),
        "duration_seconds": (end_time - start_time).total_seconds(),
        "hostname": socket.gethostname(),
        "slurm_job_id": _slurm_job_id(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        **(extra_info or {}),
    }
    _write_json(Path(run_folder) / "run_info.json", run_info)


def save_metrics(run_folder: Path, metrics: dict[str, Any]) -> None:
    """Write final metrics to `run_folder/metrics.json`.

    Args:
        run_folder: Run folder created by `create_run_folder`.
        metrics: Nested dict: task, then split (and subset), then evaluation protocol, then
            metric name.
    """
    _write_json(Path(run_folder) / "metrics.json", metrics)


def _run_git(arguments: list[str]) -> str | None:
    """Return the stripped output of a git command, or None if git is unavailable."""
    try:
        completed = subprocess.run(
            ["git", *arguments], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def _slurm_job_id() -> str | None:
    """Return the Slurm job id of the current process, or None outside Slurm."""
    return os.environ.get("SLURM_JOB_ID")


def _write_json(path: Path, content: dict[str, Any]) -> None:
    """Write `content` as indented JSON."""
    path.write_text(json.dumps(content, indent=2, default=str) + "\n", encoding="utf-8")
