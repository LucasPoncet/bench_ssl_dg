"""Unit tests for run folder creation and the files written into it."""

import json
from datetime import datetime, timedelta

import pytest
from omegaconf import OmegaConf

from dygssl.run_tracking.run_folder import (
    create_run_folder,
    save_metrics,
    save_resolved_config,
    save_run_info,
)


def build_run_folder(runs_root):
    """Create a run folder with fixed component names."""
    return create_run_folder(runs_root, "unit_test", "tiny", "feature_only_mlp", "cldg", seed=3)


def test_run_folder_name_and_layout(tmp_path):
    """The folder follows A.6: experiment/<timestamp>_<dataset>_<backbone>_<ssl>_seed<seed>."""
    run_folder = build_run_folder(tmp_path)
    assert run_folder.parent == tmp_path / "unit_test"
    assert run_folder.name.endswith("_tiny_feature_only_mlp_cldg_seed3")
    assert (run_folder / "plots").is_dir() and (run_folder / "checkpoints").is_dir()


def test_existing_run_folder_is_never_overwritten(tmp_path, monkeypatch):
    """Creating the same run folder twice raises FileExistsError."""
    fixed_time = datetime(2026, 1, 1, 12, 0, 0)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixed_time

    monkeypatch.setattr("dygssl.run_tracking.run_folder.datetime", FixedDatetime)
    build_run_folder(tmp_path)
    with pytest.raises(FileExistsError):
        build_run_folder(tmp_path)


def test_save_resolved_config_resolves_interpolations(tmp_path):
    """config.yaml holds resolved values, not interpolations."""
    run_folder = build_run_folder(tmp_path)
    config = OmegaConf.create({"seed": 3, "copied_seed": "${seed}"})
    save_resolved_config(run_folder, config)
    assert OmegaConf.load(run_folder / "config.yaml").copied_seed == 3


def test_save_run_info_and_metrics(tmp_path):
    """run_info.json holds timing and versions plus extra info; metrics.json round-trips."""
    run_folder = build_run_folder(tmp_path)
    start_time = datetime(2026, 1, 1, 12, 0, 0)
    end_time = start_time + timedelta(seconds=90)
    save_run_info(run_folder, start_time, end_time, {"pretraining_run": "runs/earlier"})
    run_info = json.loads((run_folder / "run_info.json").read_text(encoding="utf-8"))
    assert run_info["duration_seconds"] == 90
    assert run_info["pretraining_run"] == "runs/earlier"
    for key in ("git_commit", "git_dirty", "hostname", "slurm_job_id", "torch_version"):
        assert key in run_info
    metrics = {"node_classification": {"test": {"linear_probing": {"accuracy": 0.5}}}}
    save_metrics(run_folder, metrics)
    assert json.loads((run_folder / "metrics.json").read_text(encoding="utf-8")) == metrics
