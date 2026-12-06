"""Run a heuristic baseline on a downstream task and write one run folder (Hydra entry point)."""

from datetime import datetime

import hydra
import torch
from omegaconf import DictConfig

from dygssl.evaluation.scoring import score_split
from dygssl.experiment_setup import build_component, load_input_graph
from dygssl.registry import HEURISTIC_REGISTRY, METRIC_REGISTRY, TASK_REGISTRY
from dygssl.run_tracking.run_folder import (
    create_run_folder,
    save_metrics,
    save_resolved_config,
    save_run_info,
)
from dygssl.seeding import set_global_seed
from dygssl.temporal_split import split_snapshots_by_period


@hydra.main(config_path="../configs", config_name="run_heuristic", version_base=None)
def run_heuristic(config: DictConfig) -> None:
    """Predict val and test examples with the heuristic and score them.

    Args:
        config: Hydra config composed from configs/run_heuristic.yaml.
    """
    start_time = datetime.now()
    set_global_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    graph = load_input_graph(config.dataset, None, config.data_root, generator)
    task = build_component(TASK_REGISTRY, config.task)
    heuristic = build_component(HEURISTIC_REGISTRY, config.heuristic)
    split = split_snapshots_by_period(len(graph.snapshots), **config.split)
    task_split = task.build_split(graph, split, generator)
    metrics = {name: METRIC_REGISTRY.get(name)() for name in config.metrics}
    scores = {}
    for split_name in ("val", "test"):
        examples = getattr(task_split, split_name)
        predictions = heuristic.predict(graph, task_split.train, examples)
        scores |= score_split(split_name, predictions, examples, metrics)
    run_folder = create_run_folder(
        config.runs_root,
        config.experiment_name,
        config.dataset.name,
        backbone=config.heuristic.name,
        ssl_objective="heuristic",
        seed=config.seed,
    )
    save_resolved_config(run_folder, config)
    save_metrics(run_folder, {task.name: {"heuristic": scores}})
    save_run_info(run_folder, start_time, datetime.now())
    print(f"Heuristic run: {run_folder}\n{scores['test']}")


if __name__ == "__main__":
    run_heuristic()
