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


def load_input_graph(
    dataset_config: DictConfig,
    input_transform_config: DictConfig | None,
    data_root: str,
    generator: torch.Generator,
) -> DynamicGraph:
    """Load the dataset and apply the input transform (if any).

    Args:
        dataset_config: Dataset config (`name` + constructor arguments).
        input_transform_config: Input transform config, or None to use the graph as loaded.
        data_root: Root folder of the datasets.
        generator: Source of the transform's randomness.

    Returns:
        The input graph, on CPU.
    """
    graph = build_component(DATASET_REGISTRY, dataset_config).load(Path(data_root))
    if input_transform_config is None:
        return graph
    return build_component(INPUT_TRANSFORM_REGISTRY, input_transform_config)(graph, generator)


def slice_snapshots(graph: DynamicGraph, first_index: int, last_index: int) -> DynamicGraph:
    """Return the graph of snapshots first_index..last_index (both included)."""
    return replace(graph, snapshots=graph.snapshots[first_index : last_index + 1])
