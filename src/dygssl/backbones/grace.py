"""GRACE's transductive two-layer GCN (Zhu et al., 2020, Eqs. 7-8).

Deep Graph Contrastive Representation Learning, https://arxiv.org/abs/2006.04131.
Reference: https://github.com/CRIPAC-DIG/GRACE/blob/b3b5ac3/model.py (`Encoder`).

Deviations from the paper:
    - The same static encoder runs independently on every downstream snapshot to preserve
      the benchmark timeline. The inductive GraphSAGE experiments are outside this baseline.
    - Optional edge weights are passed to GCNConv for weighted aggregation experiments.
      The reference code uses unweighted edges, as do the default MOOC inputs.
"""

import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import BACKBONE_REGISTRY


@BACKBONE_REGISTRY.register("grace")
class GraceBackbone(nn.Module):
    """Encode each snapshot with two graph convolutions and a shared activation.

    Args:
        num_features: Input feature count.
        embedding_dim: Output width; the hidden layer is twice as wide.
        activation: `relu` or `prelu`, applied after both convolutions.

    Raises:
        ValueError: If the activation is unknown.
    """

    def __init__(
        self, num_features: int, embedding_dim: int = 128, activation: str = "relu"
    ) -> None:
        """Build the native GRACE encoder, sharing the PReLU slope across layers."""
        super().__init__()
        if activation not in ("relu", "prelu"):
            raise ValueError(f"Unknown GRACE activation: {activation}")
        self.embedding_dim = embedding_dim
        self.first_layer = GCNConv(num_features, 2 * embedding_dim)
        self.second_layer = GCNConv(2 * embedding_dim, embedding_dim)
        self.activation = nn.ReLU() if activation == "relu" else nn.PReLU()

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Return float embeddings [num_snapshots, num_nodes, embedding_dim]."""
        embeddings = []
        for snapshot in graph.snapshots:
            edges = snapshot.edge_index
            weights = snapshot.edge_weight
            hidden = self.activation(self.first_layer(snapshot.node_features, edges, weights))
            embeddings.append(self.activation(self.second_layer(hidden, edges, weights)))
        return torch.stack(embeddings)
