"""STDGL local connectivity encoder E_l: a stack of dynamic graph convolution layers.

Port of the local connectivity encoder of STDGL (Liu et al., WSDM 2024, section 3.2.2 (1)); no
reference code is public. Each layer computes, for every snapshot t in time order,
H^t = ReLU([ReLU(A_norm^t X^t W1) ; H^{t-1}] W2), where A_norm^t X^t W1 is a GCN convolution of
snapshot t (normalised adjacency), [ ; ] is concatenation and H^{t-1} is the same layer's output
at t - 1 (zeros before the first snapshot).

Deviations from the paper:
    - The paper stacks an unspecified number of layers; we use two (hidden_dim, then
      embedding_dim), like `per_snapshot_gcn`.
    - In a stack, we read H^{t-1} as the same layer's output at t - 1 (the paper does not say).
    - W1 and W2 have biases (PyG `GCNConv` and `nn.Linear` defaults).
"""

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch_geometric.nn import GCNConv

from dygssl.dynamic_graph import DynamicGraph


class DynamicGraphConvolution(nn.Module):
    """One dynamic graph convolution layer: H^t = ReLU([ReLU(GCN(G^t)) ; H^{t-1}] W2).

    Args:
        input_dim: Size of the layer's input node features.
        output_dim: Size of the layer's output node embeddings.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        """Create the graph convolution (W1) and the temporal mixing (W2)."""
        super().__init__()
        self.output_dim = output_dim
        self.graph_convolution = GCNConv(input_dim, output_dim)
        self.temporal_mixing = nn.Linear(2 * output_dim, output_dim)

    def forward(
        self,
        node_features: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor | None,
        previous_embeddings: Tensor,
    ) -> Tensor:
        """Combine the convolution of snapshot t with the layer's embeddings at t - 1.

        Args:
            node_features: Float tensor of shape [num_nodes, input_dim], snapshot t.
            edge_index: Long tensor of shape [2, num_edges_at_t].
            edge_weight: Float tensor of shape [num_edges_at_t], or None.
            previous_embeddings: Float tensor of shape [num_nodes, output_dim], this layer's
                output at t - 1.

        Returns:
            Float tensor of shape [num_nodes, output_dim].
        """
        current = functional.relu(self.graph_convolution(node_features, edge_index, edge_weight))
        return functional.relu(
            self.temporal_mixing(torch.cat([current, previous_embeddings], dim=1))
        )


class LocalConnectivityEncoder(nn.Module):
    """Two dynamic graph convolution layers run forward in time; causal by construction.

    Args:
        num_features: Number of node features.
        hidden_dim: Output size of the first layer.
        embedding_dim: Output size of the second layer.
    """

    def __init__(self, num_features: int, hidden_dim: int, embedding_dim: int) -> None:
        """Create the two layers."""
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DynamicGraphConvolution(num_features, hidden_dim),
                DynamicGraphConvolution(hidden_dim, embedding_dim),
            ]
        )

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Encode every snapshot, carrying each layer's embeddings from t - 1 to t.

        Args:
            graph: Input dynamic graph.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim]; row t only depends
            on snapshots <= t.
        """
        first_node_features = graph.snapshots[0].node_features
        previous = [
            first_node_features.new_zeros(graph.num_nodes, layer.output_dim)
            for layer in self.layers
        ]
        node_embeddings = []
        for snapshot in graph.snapshots:
            hidden = snapshot.node_features
            for layer_index, layer in enumerate(self.layers):
                hidden = layer(
                    hidden, snapshot.edge_index, snapshot.edge_weight, previous[layer_index]
                )
                previous[layer_index] = hidden
            node_embeddings.append(hidden)
        return torch.stack(node_embeddings)
