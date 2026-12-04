"""Evaluate a pretrained backbone on a task and write one run folder (Hydra entry point)."""

import hydra
from omegaconf import DictConfig


@hydra.main(config_path="../configs", config_name="evaluate_embeddings", version_base=None)
def evaluate_embeddings(config: DictConfig) -> None:
    """Evaluate a pretrained backbone on a task and write one run folder (Hydra entry point).

    Args:
        config: Hydra config composed from configs/evaluate_embeddings.yaml.

    Raises:
        NotImplementedError: Always, until the script is implemented (INF-04 to INF-06).
    """
    raise NotImplementedError(
        "Load the backbone from config.pretraining_run; build the task split; subsample training "
        "examples if evaluation.label_fraction < 1; dispatch on evaluation.protocol "
        "(linear_probing | fine_tuning); save metrics.json and run_info.json with "
        "pretraining_run."
    )


if __name__ == "__main__":
    evaluate_embeddings()
