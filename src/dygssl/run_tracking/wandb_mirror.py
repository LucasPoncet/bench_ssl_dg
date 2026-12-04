"""Optional Weights & Biases mirroring of a run folder (off by default; the run folder wins)."""

from pathlib import Path

from omegaconf import DictConfig


def mirror_run_folder_to_wandb(run_folder: Path, logging_config: DictConfig) -> None:
    """Upload the contents of a finished run folder to Weights & Biases.

    Does nothing when `logging_config.wandb.enabled` is false. The run folder stays the source
    of truth (docs/contributing.md, A.6); W&B only mirrors it.

    Args:
        run_folder: Finished run folder.
        logging_config: The `logging` config group (wandb.enabled, wandb.mode, project, entity).

    Raises:
        NotImplementedError: Always, until mirroring is implemented (task board INF-08).
    """
    raise NotImplementedError(
        "If enabled: wandb.init(project, entity, mode, config=config.yaml), log each row of "
        "training_curve.csv, set metrics.json as the summary, upload plots/; never checkpoints."
    )
