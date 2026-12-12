"""Limit the history available for SSL training."""

from dataclasses import replace

import torch

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import INPUT_TRANSFORM_REGISTRY


@INPUT_TRANSFORM_REGISTRY.register("context_window")
class ContextWindow:
    """Keep a single chronological suffix, not a rolling window at each prediction.

    Args:
        k: Maximum number of snapshots to keep.

    Raises:
        ValueError: If `k` is not a positive integer.
    """

    def __init__(self, k: int = 5) -> None:
        """Set the training history length."""
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer.")
        self.k = k

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Return the last `k` snapshots, or the full period if shorter."""
        return replace(graph, snapshots=graph.snapshots[-self.k :])
