"""Protocol for label-free representation diagnostics (RankMe, LiDAR, temporal smoothness)."""

from typing import Protocol

import torch

from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph


class RepresentationDiagnostic(Protocol):
    """Label-free measure of the embeddings, logged during pretraining.

    It receives the backbone (not only embeddings) so that view-based measures such as LiDAR
    can build their own views (assumption A20).

    Invariants:
        - Returns a finite Python float.
        - All randomness comes from `generator`.
    """

    def __call__(
        self, backbone: DynamicGraphBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> float:
        """Compute the diagnostic.

        Args:
            backbone: Encoder to diagnose.
            graph: Graph on which embeddings are computed.
            generator: Source of all randomness.

        Returns:
            The diagnostic value.
        """
        ...
