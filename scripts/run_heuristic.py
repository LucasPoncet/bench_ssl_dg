"""Run a heuristic baseline on a downstream task and write one run folder (Hydra entry point)."""

import hydra
from omegaconf import DictConfig


@hydra.main(config_path="../configs", config_name="run_heuristic", version_base=None)
def run_heuristic(config: DictConfig) -> None:
    """Run a heuristic baseline on a downstream task and write one run folder (Hydra entry point).

    Args:
        config: Hydra config composed from configs/run_heuristic.yaml.

    Raises:
        NotImplementedError: Always, until the script is implemented (task board HEU-01..03).
    """
    raise NotImplementedError(
        "Build the dataset and task split; heuristic.predict on val and test; score with the "
        "configured metrics overall and per subset; save metrics.json."
    )


if __name__ == "__main__":
    run_heuristic()
