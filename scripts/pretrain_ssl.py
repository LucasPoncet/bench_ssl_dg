"""Pretrain a backbone with an SSL objective and write one run folder (Hydra entry point)."""

import hydra
from omegaconf import DictConfig


@hydra.main(config_path="../configs", config_name="pretrain_ssl", version_base=None)
def pretrain_ssl(config: DictConfig) -> None:
    """Pretrain a backbone with an SSL objective and write one run folder (Hydra entry point).

    Args:
        config: Hydra config composed from configs/pretrain_ssl.yaml.

    Raises:
        NotImplementedError: Always, until the script is implemented (task board INF-03).
    """
    raise NotImplementedError(
        "Seed; build dataset, input transform, temporal split, backbone, objective, diagnostics "
        "from the registries; create the run folder; pretrain on graph.up_to(last training "
        "snapshot); save config, run_info, checkpoint."
    )


if __name__ == "__main__":
    pretrain_ssl()
