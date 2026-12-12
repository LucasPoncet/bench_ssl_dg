"""Static SSL input using only the final snapshot of a period."""

from dataclasses import replace

import torch

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import INPUT_TRANSFORM_REGISTRY


@INPUT_TRANSFORM_REGISTRY.register("last_snapshot")
class LastSnapshot:
    """Keep the most recent snapshot without changing the global node set."""

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Return a one-snapshot graph; no randomness is used."""
        return replace(graph, snapshots=graph.snapshots[-1:])
