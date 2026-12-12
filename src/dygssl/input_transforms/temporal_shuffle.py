"""Temporal control that permutes whole training snapshots once per run."""

from dataclasses import replace

import torch

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import INPUT_TRANSFORM_REGISTRY


@INPUT_TRANSFORM_REGISTRY.register("temporal_shuffle")
class TemporalShuffle:
    """Remove chronological order while preserving each snapshot intact."""

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Return a permutation drawn without replacement using `generator`."""
        order = torch.randperm(len(graph.snapshots), generator=generator, device=generator.device)
        return replace(graph, snapshots=[graph.snapshots[index] for index in order.tolist()])
