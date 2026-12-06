"""Per-snapshot GCN: one 2-layer GCN, with shared weights, applied to each snapshot independently.

Matches the `gcn` encoder of the DELOS repository (`src/world_models/delos_encoder.py`,
`GCNNodeEncoder`): linear, neighbour aggregation, GELU, linear, neighbour aggregation. Here the
aggregation is PyG's sparse `GCNConv` instead of a dense normalised adjacency.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch_geometric.nn import GCNConv

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import BACKBONE_REGISTRY


@BACKBONE_REGISTRY.register("per_snapshot_gcn")
class PerSnapshotGCN(nn.Module):
    """2-layer GCN applied to every snapshot with the same weights; no memory across time.

    Row t of the output only depends on snapshot t, so the backbone is causal.

    Args:
        num_features: Number of node features.
        hidden_dim: Width of the first GCN layer.
        embedding_dim: Size of the node embeddings.
    """

    def __init__(self, num_features: int, hidden_dim: int = 128, embedding_dim: int = 128) -> None:
        """Create the two GCN layers."""
        super().__init__()
        self.embedding_dim = embedding_dim
        self.first_layer = GCNConv(num_features, hidden_dim)
        self.second_layer = GCNConv(hidden_dim, embedding_dim)

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Encode every snapshot.

        Args:
            graph: Input dynamic graph.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        node_embeddings = []
        for snapshot in graph.snapshots:
            hidden = self.first_layer(
                snapshot.node_features, snapshot.edge_index, snapshot.edge_weight
            )
            hidden = functional.gelu(hidden)
            node_embeddings.append(
                self.second_layer(hidden, snapshot.edge_index, snapshot.edge_weight)
            )
        return torch.stack(node_embeddings)
