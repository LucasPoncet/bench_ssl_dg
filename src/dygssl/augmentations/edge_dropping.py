"""GRACE removing edges (Zhu et al., 2020, Eq. 3, https://arxiv.org/abs/2006.04131).

Reference: https://github.com/CRIPAC-DIG/GRACE/blob/b3b5ac3/train.py (`dropout_adj`).
Like the reference, this samples each stored direction independently. The explicit generator
replaces PyG's global RNG for reproducibility; any retained weights stay aligned.
"""

from dataclasses import replace

import torch

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import AUGMENTATION_REGISTRY


@AUGMENTATION_REGISTRY.register("edge_dropping")
class EdgeDropping:
    """Drop each stored edge independently, leaving all nodes in the view.

    Args:
        drop_rate: Probability of removing an edge.

    Raises:
        ValueError: If the probability is outside [0, 1].
    """

    def __init__(self, drop_rate: float = 0.2) -> None:
        """Set the edge removal probability."""
        if not 0 <= drop_rate <= 1:
            raise ValueError("drop_rate must be in [0, 1].")
        self.drop_rate = drop_rate

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Draw a fresh edge mask for each snapshot without changing node activity."""
        snapshots = []
        for snapshot in graph.snapshots:
            edges, weights = snapshot.edge_index, snapshot.edge_weight
            draws = torch.rand(edges.shape[1], generator=generator, device=generator.device)
            keep = (draws >= self.drop_rate).to(edges.device)
            snapshots.append(
                replace(
                    snapshot,
                    edge_index=edges[:, keep],
                    edge_weight=None if weights is None else weights[keep],
                )
            )
        return replace(graph, snapshots=snapshots)
