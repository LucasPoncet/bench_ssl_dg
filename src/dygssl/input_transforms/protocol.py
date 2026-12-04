"""Protocol for input transforms, applied once to the whole input graph."""

from typing import Protocol

import torch

from dygssl.dynamic_graph import DynamicGraph


class InputTransform(Protocol):
    """Transforms the whole input graph once, before pretraining or evaluation.

    Examples: `last_snapshot`, `aggregated_snapshot`, `temporal_shuffle`, `context_window`.

    Invariants:
        - Must not modify its input; returns a new DynamicGraph.
        - The output is a valid DynamicGraph.
        - Deterministic for a fixed generator state; uses no global random generator.
    """

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Return the transformed graph.

        Args:
            graph: Input graph; not modified.
            generator: Source of all randomness.

        Returns:
            A new DynamicGraph.
        """
        ...
