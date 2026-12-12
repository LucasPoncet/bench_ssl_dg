"""Build components and the input graph from Hydra configs (shared by the scripts)."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf

import dygssl.backbones  # noqa: F401  (registers the components)
import dygssl.datasets  # noqa: F401  (registers the components)
import dygssl.diagnostics  # noqa: F401  (registers the components)
import dygssl.heuristics  # noqa: F401  (registers the components)
import dygssl.input_transforms  # noqa: F401  (registers the components)
import dygssl.metrics  # noqa: F401  (registers the components)
import dygssl.readout_heads  # noqa: F401  (registers the components)
import dygssl.ssl_objectives  # noqa: F401  (registers the components)
import dygssl.tasks  # noqa: F401  (registers the components)
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import DATASET_REGISTRY, INPUT_TRANSFORM_REGISTRY, Registry
from dygssl.temporal_split import TemporalSplit


def build_component(
    registry: Registry, component_config: DictConfig, **extra_arguments: Any
) -> Any:
    """Instantiate `registry[component_config.name]` with the config's other keys.

    Args:
        registry: Registry of the component's plug-in type.
        component_config: Config with a `name` key and the constructor arguments.
        **extra_arguments: Arguments fixed by the pipeline (e.g. `num_features`).

    Returns:
        The component.
    """
    arguments = OmegaConf.to_container(component_config, resolve=True)
    name = arguments.pop("name")
    return registry.get(name)(**arguments, **extra_arguments)


def load_input_graph(dataset_config: DictConfig, data_root: str) -> DynamicGraph:
    """Load the original chronology for splitting and downstream evaluation.

    Args:
        dataset_config: Dataset config (`name` + constructor arguments).
        data_root: Root folder of the datasets.

    Returns:
        The untransformed graph, on CPU.
    """
    return build_component(DATASET_REGISTRY, dataset_config).load(Path(data_root))


def prepare_pretraining_graphs(
    graph: DynamicGraph,
    split: TemporalSplit,
    input_transform_config: DictConfig,
    validation_context_snapshots: int,
    generator: torch.Generator,
) -> tuple[DynamicGraph, DynamicGraph]:
    """Build SSL inputs without changing the periods or exposing the test set.

    Args:
        graph: Original chronological graph.
        split: Periods computed on the original graph.
        input_transform_config: Transform applied once, before the epoch loop.
        validation_context_snapshots: Training history for temporal validation only.
        generator: Source of randomness for the transform.

    Returns:
        The training and validation graphs. Static views collapse each period separately;
        temporal controls change only the training input.

    Raises:
        ValueError: If a negative context would drop validation snapshots.
    """
    if validation_context_snapshots < 0:
        raise ValueError("validation_context_snapshots must be non-negative.")
    transform = build_component(INPUT_TRANSFORM_REGISTRY, input_transform_config)
    training_graph = transform(graph.up_to(split.train_snapshot_indices[-1]), generator)
    first_val, last_val = split.val_snapshot_indices[0], split.val_snapshot_indices[-1]
    if input_transform_config.name in ("last_snapshot", "aggregated_snapshot"):
        validation_graph = transform(slice_snapshots(graph, first_val, last_val), generator)
    else:
        # Do not reintroduce history excluded by a training window during model selection.
        context = min(validation_context_snapshots, len(training_graph.snapshots))
        validation_graph = slice_snapshots(graph, first_val - context, last_val)
    return training_graph, validation_graph


def slice_snapshots(graph: DynamicGraph, first_index: int, last_index: int) -> DynamicGraph:
    """Return the graph of snapshots first_index..last_index (both included)."""
    return replace(graph, snapshots=graph.snapshots[first_index : last_index + 1])
