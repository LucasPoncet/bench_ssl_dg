"""MaskDGNN backbone: linear GCN on each snapshot, then a frequency-enhancing layer over time.

MaskDGNN (He, Li, Zhao, Liu, He, Yu, "MaskDGNN: Self-Supervised Dynamic Graph Neural Networks
with Activeness-aware Temporal Masking", IJCAI 2025, https://www.ijcai.org/proceedings/2025/0322),
section 4.2; reference code: https://github.com/sigma-ouc/2025IJCAI-MaskDGNN
(`model/MaskDGNN.py`). The graph convolutional encoder is a 2-layer GCN without nonlinearity,
H^(l) = A_hat H^(l-1) W^(l) (Eq. 10). The adaptive frequency enhancing layer transforms the
embeddings of the last L snapshots with an FFT along time, multiplies them by a learnable
complex tensor W, transforms them back, and adds the result to its input after dropout:

    H <- H + Dropout(IFFT(W * FFT(H)))                                             (Eq. 11-14)

The edge masking and the edge decoder only serve the training loss, so they live in
`augmentations/activeness_edge_masking.py` and `ssl_objectives/mask_dgnn.py`.

Deviations from the paper:
    - Causality (A.5.1): row t is filtered over the window of snapshots t - L + 1 .. t and only
      the last position of the filtered window is kept. The first windows are padded by
      repeating snapshot 0. The paper does not say which snapshots form the L positions.
    - The reference code applies the FFT over the node axis (length num_nodes), with one complex
      weight per embedding channel; we follow the paper ("along the temporal dimension", W of
      shape [L / 2 + 1, d]), because a filter over the node axis depends on the node ordering.
    - Not ported from the reference code (absent from the paper): the affine skip connection of
      each GCN layer and the L2 normalisation of the output embeddings.
"""

import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import BACKBONE_REGISTRY


class FrequencyEnhancingLayer(nn.Module):
    """Learnable complex filter applied to the FFT of each node's last `window_size` embeddings.

    Multiplying the spectrum of a window by W and keeping the last position of the inverse
    transform equals a weighted sum of the window, with weights IFFT(W). The layer computes this
    sum directly, which avoids building a [num_snapshots, window_size, num_nodes, dim] tensor.

    Args:
        embedding_dim: Size d of the node embeddings.
        window_size: Number L of snapshots in the filtered window.
    """

    def __init__(self, embedding_dim: int, window_size: int) -> None:
        """Create the complex weights, stored as [embedding_dim, window_size // 2 + 1, 2]."""
        super().__init__()
        self.window_size = window_size
        self.frequency_weights = nn.Parameter(torch.randn(embedding_dim, window_size // 2 + 1, 2))

    def forward(self, node_embeddings: Tensor) -> Tensor:
        """Filter every node's embedding sequence along time, causally.

        Args:
            node_embeddings: Float tensor of shape [num_snapshots, num_nodes, embedding_dim].

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim]; row t only depends
            on rows t - window_size + 1 .. t of the input.
        """
        lag_weights = torch.fft.irfft(
            torch.view_as_complex(self.frequency_weights), n=self.window_size
        )
        snapshot_indices = torch.arange(node_embeddings.shape[0], device=node_embeddings.device)
        filtered_embeddings = torch.zeros_like(node_embeddings)
        for lag in range(self.window_size):
            lagged_embeddings = node_embeddings[(snapshot_indices - lag).clamp(min=0)]
            filtered_embeddings = filtered_embeddings + lagged_embeddings * lag_weights[:, lag]
        return filtered_embeddings


@BACKBONE_REGISTRY.register("mask_dgnn")
class MaskDgnnBackbone(nn.Module):
    """One 2-layer linear GCN applied to every snapshot, then the frequency layer over time.

    The GCN weights are shared across snapshots. Causal: the GCN reads snapshot t only and the
    frequency layer reads snapshots <= t.

    Args:
        num_features: Number of node features.
        embedding_dim: Size d of the node embeddings (also the width of the first GCN layer).
        window_size: Number L of snapshots filtered by the frequency-enhancing layer.
        dropout: Dropout rate applied to the filtered embeddings (Eq. 14).
    """

    def __init__(
        self,
        num_features: int,
        embedding_dim: int = 64,
        window_size: int = 8,
        dropout: float = 0.1,
    ) -> None:
        """Create the two GCN layers and the frequency-enhancing layer."""
        super().__init__()
        self.embedding_dim = embedding_dim
        self.first_layer = GCNConv(num_features, embedding_dim)
        self.second_layer = GCNConv(embedding_dim, embedding_dim)
        self.frequency_layer = FrequencyEnhancingLayer(embedding_dim, window_size)
        self.dropout = nn.Dropout(dropout)

    def encode_snapshots(self, graph: DynamicGraph) -> Tensor:
        """Apply the linear GCN to every snapshot independently (Eq. 10).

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
            node_embeddings.append(
                self.second_layer(hidden, snapshot.edge_index, snapshot.edge_weight)
            )
        return torch.stack(node_embeddings)

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Encode every snapshot, then enhance the embeddings along time (Eq. 14).

        Args:
            graph: Input dynamic graph.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        node_embeddings = self.encode_snapshots(graph)
        return node_embeddings + self.dropout(self.frequency_layer(node_embeddings))
