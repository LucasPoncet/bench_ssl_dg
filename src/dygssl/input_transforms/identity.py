"""Identity input transform: the graph is used as loaded."""

from dataclasses import replace

import torch

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import INPUT_TRANSFORM_REGISTRY


@INPUT_TRANSFORM_REGISTRY.register("identity")
class IdentityTransform:
    """Return a new DynamicGraph holding the same snapshots."""

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Return a shallow copy of `graph` (its tensors are never modified)."""
        return replace(graph, snapshots=list(graph.snapshots))
