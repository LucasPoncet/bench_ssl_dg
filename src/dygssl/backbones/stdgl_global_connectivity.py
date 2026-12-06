"""STDGL global connectivity encoder E_g: edge convolution and node aggregation on sub-graphs.

Port of the global connectivity encoder of STDGL (Liu et al., WSDM 2024, section 3.2.2 (2),
Eq. 1); no reference code is public. The nodes are split into sub-graphs of M nodes. For
sub-graph k with adjacency A_k (M x M), the semantically augmented adjacency is B_k = A_k * S
(element-wise), with a learned S in [0, 1]^{M x M}. Edge convolution, with C cross-shaped kernels
that read row i and column j of edge (i, j):

    F_k[c, i, j] = sum_m w^v[c, m] B_k[i, m] + sum_m w^h[c, m] B_k[m, j]

Node aggregation (a 1 x M kernel over row i of F_k, D output channels):

    H_k[i, d] = sum_{c, j} w^a[d, c, j] F_k[c, i, j]

Because F_k is a row term plus a column term, H_k[i, d] = sum_c r_k[i, c] sum_j w^a[d, c, j] +
sum_{c, j} w^a[d, c, j] q_k[j, c], with r_k[i, c] = sum_m w^v[c, m] B_k[i, m] and q_k[j, c] =
sum_m w^h[c, m] B_k[m, j]. We compute r and q by scattering over the edges, so the edge
embeddings F_k ([C, M, M] per sub-graph) are never built: same values, O(num_edges * C) memory.
Each snapshot is encoded on its own, so the encoder is causal.

Deviations from the paper:
    - Sub-graphs: the Cluster-GCN (METIS) partition the paper cites is not ported (it needs
      compiled extensions, assumption A5, and a partition computed from the data would have to
      be stored with the weights). Node i belongs to sub-graph i // M, at position i % M. As in
      the paper, edges between two sub-graphs are not seen by E_g; here, which edges these are
      depends on the dataset's node order.
    - The aggregation weights w^a are indexed by position in the sub-graph ([D, C, M]) and
      shared by all sub-graphs, like S, w^v and w^h. The paper writes w^a_i in R^{1 x N_t},
      which would tie the parameters to the number of nodes.
    - S = sigmoid(learned logits), initialised at 0.5 (the paper only says S in [0, 1]).
    - The number C of kernels is not given in the paper (`edge_channels`, default 32).
    - The aggregation has a bias. As in Eq. 1 and the aggregation formula, E_g has no
      activation function.
"""

import math

import torch
from torch import Tensor, nn

from dygssl.dynamic_graph import DynamicGraph


class GlobalConnectivityEncoder(nn.Module):
    """Edge convolution + node aggregation on sub-graphs of M consecutive node indices.

    Args:
        embedding_dim: Size D of the output node embeddings.
        subgraph_size: Number M of nodes per sub-graph.
        edge_channels: Number C of cross-shaped edge convolution kernels.
    """

    def __init__(self, embedding_dim: int, subgraph_size: int, edge_channels: int) -> None:
        """Create S, the vertical/horizontal kernels and the aggregation weights."""
        super().__init__()
        self.subgraph_size = subgraph_size
        self.semantic_augmentation_logits = nn.Parameter(torch.zeros(subgraph_size, subgraph_size))
        kernel_bound = 1.0 / math.sqrt(subgraph_size)
        self.row_kernels = nn.Parameter(
            torch.empty(edge_channels, subgraph_size).uniform_(-kernel_bound, kernel_bound)
        )
        self.column_kernels = nn.Parameter(
            torch.empty(edge_channels, subgraph_size).uniform_(-kernel_bound, kernel_bound)
        )
        aggregation_bound = 1.0 / math.sqrt(edge_channels * subgraph_size)
        self.aggregation_weights = nn.Parameter(
            torch.empty(embedding_dim, edge_channels, subgraph_size).uniform_(
                -aggregation_bound, aggregation_bound
            )
        )
        self.aggregation_bias = nn.Parameter(torch.zeros(embedding_dim))

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Encode every snapshot independently.

        Args:
            graph: Input dynamic graph.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        return torch.stack(
            [
                self.encode_snapshot(snapshot.edge_index, snapshot.edge_weight, graph.num_nodes)
                for snapshot in graph.snapshots
            ]
        )

    def encode_snapshot(
        self, edge_index: Tensor, edge_weight: Tensor | None, num_nodes: int
    ) -> Tensor:
        """Compute H_g for one snapshot.

        Args:
            edge_index: Long tensor of shape [2, num_edges]; edge (i, j) is A[i, j].
            edge_weight: Float tensor of shape [num_edges], or None for weight 1.
            num_nodes: Number of nodes of the graph.

        Returns:
            Float tensor of shape [num_nodes, embedding_dim].
        """
        row_terms, column_terms = self.edge_convolution_terms(edge_index, edge_weight, num_nodes)
        num_subgraphs = math.ceil(num_nodes / self.subgraph_size)
        padded_column_terms = column_terms.new_zeros(
            num_subgraphs * self.subgraph_size, column_terms.shape[1]
        )
        padded_column_terms[:num_nodes] = column_terms
        subgraph_offsets = torch.einsum(
            "kjc,dcj->kd",
            padded_column_terms.view(num_subgraphs, self.subgraph_size, -1),
            self.aggregation_weights,
        )
        node_subgraphs = torch.arange(num_nodes, device=row_terms.device) // self.subgraph_size
        return (
            row_terms @ self.aggregation_weights.sum(dim=2).T
            + subgraph_offsets[node_subgraphs]
            + self.aggregation_bias
        )

    def edge_convolution_terms(
        self, edge_index: Tensor, edge_weight: Tensor | None, num_nodes: int
    ) -> tuple[Tensor, Tensor]:
        """Return the row terms r and column terms q of the edge convolution, per node.

        Only edges inside one sub-graph are used.

        Args:
            edge_index: Long tensor of shape [2, num_edges].
            edge_weight: Float tensor of shape [num_edges], or None for weight 1.
            num_nodes: Number of nodes of the graph.

        Returns:
            r and q, two float tensors of shape [num_nodes, edge_channels].
        """
        sources, targets = edge_index
        if edge_weight is None:
            edge_weight = torch.ones(sources.numel(), device=sources.device)
        is_inside_subgraph = sources // self.subgraph_size == targets // self.subgraph_size
        sources, targets = sources[is_inside_subgraph], targets[is_inside_subgraph]
        source_positions = sources % self.subgraph_size
        target_positions = targets % self.subgraph_size
        semantic_augmentation = torch.sigmoid(self.semantic_augmentation_logits)
        augmented_weights = (
            edge_weight[is_inside_subgraph]
            * semantic_augmentation[source_positions, target_positions]
        ).unsqueeze(1)
        num_channels = self.row_kernels.shape[0]
        row_terms = augmented_weights.new_zeros(num_nodes, num_channels).index_add(
            0, sources, augmented_weights * self.row_kernels[:, target_positions].T
        )
        column_terms = augmented_weights.new_zeros(num_nodes, num_channels).index_add(
            0, targets, augmented_weights * self.column_kernels[:, source_positions].T
        )
        return row_terms, column_terms
