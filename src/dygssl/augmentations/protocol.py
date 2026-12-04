"""Protocol for graph augmentations: stochastic views used inside SSL objectives."""

from typing import Protocol

import torch

from dygssl.dynamic_graph import DynamicGraph


class GraphAugmentation(Protocol):
    """Builds one stochastic view of a dynamic graph, for use inside an SSL objective.

    Invariants:
        - Must not modify its input; returns a new DynamicGraph.
        - The output is a valid DynamicGraph.
        - Deterministic for a fixed generator state; uses no global random generator.
    """

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Return an augmented view of the graph.

        Args:
            graph: Input graph; not modified.
            generator: Source of all randomness.

        Returns:
            A new DynamicGraph.
        """
        ...
