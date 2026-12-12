"""Protocol for input transforms, applied once per SSL input after splitting."""

from typing import Protocol

import torch

from dygssl.dynamic_graph import DynamicGraph


class InputTransform(Protocol):
    """Transform the supplied period once before SSL pretraining.

    Examples: `last_snapshot`, `aggregated_snapshot`, `temporal_shuffle`, `context_window`.

    Invariants:
        - Must not modify its input; returns a new DynamicGraph.
        - The output is a valid DynamicGraph.
        - Deterministic for a fixed generator state; uses no global random generator.
    """

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Return the transformed graph.

        Args:
            graph: One permitted SSL period; not modified.
            generator: Source of all randomness.

        Returns:
            A new DynamicGraph.
        """
        ...
