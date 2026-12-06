"""RankMe: effective rank of the embeddings (Garrido et al., ICML 2023)."""

import torch

from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import DIAGNOSTIC_REGISTRY

EPSILON = 1e-7


@DIAGNOSTIC_REGISTRY.register("rankme")
class RankMe:
    """exp(entropy of the normalised singular values) of the last snapshot's active embeddings."""

    def __call__(
        self, backbone: DynamicGraphBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> float:
        """Compute RankMe on the last snapshot: in [1, embedding_dim], higher = less collapse."""
        with torch.no_grad():
            embeddings = backbone(graph)[-1][graph.snapshots[-1].active_node_mask]
        singular_values = torch.linalg.svdvals(embeddings.float())
        distribution = singular_values / singular_values.sum() + EPSILON
        return float(torch.exp(-(distribution * distribution.log()).sum()))
