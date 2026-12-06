"""Evaluate a pretrained backbone on a task and write one run folder (Hydra entry point)."""

from datetime import datetime
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from dygssl.evaluation.label_subsampling import subsample_training_examples
from dygssl.evaluation.linear_probing import evaluate_by_linear_probing
from dygssl.experiment_setup import build_component, load_input_graph
from dygssl.registry import BACKBONE_REGISTRY, METRIC_REGISTRY, READOUT_HEAD_REGISTRY, TASK_REGISTRY
from dygssl.run_tracking.run_folder import (
    create_run_folder,
    save_metrics,
    save_resolved_config,
    save_run_info,
)
from dygssl.seeding import set_global_seed
from dygssl.tasks.task_examples import TaskSplit
from dygssl.temporal_split import split_snapshots_by_period


@hydra.main(config_path="../configs", config_name="evaluate_embeddings", version_base=None)
def evaluate_embeddings(config: DictConfig) -> None:
    """Rebuild the pretrained backbone, fit the readout head and score it on val and test.

    Args:
        config: Hydra config composed from configs/evaluate_embeddings.yaml.

    Raises:
        NotImplementedError: If `evaluation.protocol` is not linear_probing (INF-05).
    """
    if config.evaluation.protocol != "linear_probing":
        raise NotImplementedError(f"Protocol '{config.evaluation.protocol}' (task board INF-05).")
    start_time = datetime.now()
    set_global_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    pretraining_run = Path(config.pretraining_run)
    pretraining_config = OmegaConf.load(pretraining_run / "config.yaml")
    graph = load_input_graph(
        pretraining_config.dataset, pretraining_config.input_transform, config.data_root, generator
    ).to(torch.device(config.device))
    backbone_config = OmegaConf.merge(pretraining_config.backbone, config.backbone_overrides)
    backbone = build_component(BACKBONE_REGISTRY, backbone_config, num_features=graph.num_features)
    backbone.load_state_dict(
        torch.load(pretraining_run / "checkpoints" / "backbone.pt", map_location=config.device)
    )
    backbone.to(config.device)
    task = build_component(TASK_REGISTRY, config.task)
    split = split_snapshots_by_period(len(graph.snapshots), **pretraining_config.split)
    task_split = task.build_split(graph, split, generator)
    task_split = TaskSplit(
        train=subsample_training_examples(
            task_split.train, config.evaluation.label_fraction, generator
        ),
        val=task_split.val,
        test=task_split.test,
    )
    readout_head = build_component(
        READOUT_HEAD_REGISTRY,
        config.readout_head,
        input_dim=backbone.embedding_dim,
        output_dim=task.output_dim(graph),
    ).to(config.device)
    scores = evaluate_by_linear_probing(
        backbone,
        readout_head,
        task,
        graph,
        task_split,
        metrics={name: METRIC_REGISTRY.get(name)() for name in config.metrics},
        num_epochs=config.evaluation.num_epochs,
        learning_rate=config.evaluation.learning_rate,
        weight_decay=config.evaluation.weight_decay,
    )
    run_folder = create_run_folder(
        config.runs_root,
        config.experiment_name,
        pretraining_config.dataset.name,
        backbone_config.name,
        pretraining_config.ssl_objective.name,
        config.seed,
    )
    save_resolved_config(run_folder, config)
    save_metrics(run_folder, {task.name: {config.evaluation.protocol: scores}})
    save_run_info(run_folder, start_time, datetime.now(), {"pretraining_run": str(pretraining_run)})
    print(f"Evaluation run: {run_folder}\n{scores['test']}")


if __name__ == "__main__":
    evaluate_embeddings()
