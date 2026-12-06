"""Pretrain a backbone with an SSL objective and write one run folder (Hydra entry point)."""

from datetime import datetime

import hydra
import torch
from omegaconf import DictConfig

from dygssl.experiment_setup import build_component, load_input_graph, slice_snapshots
from dygssl.registry import BACKBONE_REGISTRY, DIAGNOSTIC_REGISTRY, SSL_OBJECTIVE_REGISTRY
from dygssl.run_tracking.run_folder import create_run_folder, save_resolved_config, save_run_info
from dygssl.seeding import set_global_seed
from dygssl.temporal_split import split_snapshots_by_period
from dygssl.training.pretraining_loop import pretrain_backbone


@hydra.main(config_path="../configs", config_name="pretrain_ssl", version_base=None)
def pretrain_ssl(config: DictConfig) -> None:
    """Pretrain on the training period, select on the validation period, save the checkpoint.

    Args:
        config: Hydra config composed from configs/pretrain_ssl.yaml.

    Raises:
        ValueError: If the SSL objective is not compatible with the backbone.
    """
    start_time = datetime.now()
    set_global_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    compatible_backbones = SSL_OBJECTIVE_REGISTRY.get(
        config.ssl_objective.name
    ).compatible_backbones
    if compatible_backbones is not None and config.backbone.name not in compatible_backbones:
        raise ValueError(f"{config.ssl_objective.name} only runs with {compatible_backbones}.")
    graph = load_input_graph(config.dataset, config.input_transform, config.data_root, generator)
    graph = graph.to(torch.device(config.device))
    split = split_snapshots_by_period(len(graph.snapshots), **config.split)
    training_graph = graph.up_to(split.train_snapshot_indices[-1])
    validation_graph = slice_snapshots(
        graph,
        max(0, split.val_snapshot_indices[0] - config.training.validation_context_snapshots),
        split.val_snapshot_indices[-1],
    )
    backbone = build_component(BACKBONE_REGISTRY, config.backbone, num_features=graph.num_features)
    ssl_objective = build_component(
        SSL_OBJECTIVE_REGISTRY, config.ssl_objective, embedding_dim=backbone.embedding_dim
    )
    backbone.to(config.device)
    ssl_objective.to(config.device)
    run_folder = create_run_folder(
        config.runs_root,
        config.experiment_name,
        config.dataset.name,
        config.backbone.name,
        config.ssl_objective.name,
        config.seed,
    )
    save_resolved_config(run_folder, config)
    pretrain_backbone(
        backbone,
        ssl_objective,
        training_graph,
        validation_graph,
        diagnostics={name: DIAGNOSTIC_REGISTRY.get(name)() for name in config.diagnostics.names},
        num_epochs=config.training.num_epochs,
        steps_per_epoch=config.training.steps_per_epoch,
        learning_rate=config.training.learning_rate,
        early_stopping_patience=config.training.early_stopping_patience,
        diagnostics_every_n_epochs=config.diagnostics.every_n_epochs,
        run_folder=run_folder,
        generator=generator,
    )
    save_run_info(run_folder, start_time, datetime.now())
    print(f"Pretraining run: {run_folder}")


if __name__ == "__main__":
    pretrain_ssl()
