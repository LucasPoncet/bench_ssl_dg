"""STDGL backbone: temporal shift and temporal consistency encoders with independent weights.

STDGL (Liu, Wen, Cao, Yang, Li, Zaiane, "Capturing Temporal Node Evolution via Self-supervised
Learning: A New Perspective on Dynamic Graph Learning", WSDM 2024,
https://doi.org/10.1145/3616855.3635765); no reference code is public, this port follows the
paper. Each of the two temporal-aware encoders (section 3.2.2) sums a local connectivity encoder
E_l (`stdgl_local_connectivity.py`) and a global connectivity encoder E_g
(`stdgl_global_connectivity.py`): F_s^t = H_{l,s}^t + H_{g,s}^t and F_c^t = H_{l,c}^t + H_{g,c}^t.
The SSL objective (`ssl_objectives/stdgl.py`) disentangles them; the benchmark then evaluates
`output="shift"` (the paper's STDGL-s), `"consistency"` (STDGL-c) or `"both"` (STDGL-both).

Deviations from the paper:
    - STDGL-both: the paper does not say how the two embeddings are combined; we sum them, as
      the cross decoder does, so that embedding_dim is the same for the three outputs.
    - See the two encoder modules for their own deviations.
"""

from torch import Tensor, nn

from dygssl.backbones.stdgl_global_connectivity import GlobalConnectivityEncoder
from dygssl.backbones.stdgl_local_connectivity import LocalConnectivityEncoder
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import BACKBONE_REGISTRY

BACKBONE_OUTPUTS = ("shift", "consistency", "both")


class TemporalAwareEncoder(nn.Module):
    """F^t = E_l(G^t, G^{t-1}) + E_g(G^t): local plus global connectivity embeddings.

    Args:
        num_features: Number of node features.
        hidden_dim: Width of the first local connectivity layer.
        embedding_dim: Size of the node embeddings.
        subgraph_size: Number M of nodes per sub-graph of the global connectivity encoder.
        edge_channels: Number of cross-shaped edge convolution kernels.
    """

    def __init__(
        self,
        num_features: int,
        hidden_dim: int,
        embedding_dim: int,
        subgraph_size: int,
        edge_channels: int,
    ) -> None:
        """Create the local and global connectivity encoders."""
        super().__init__()
        self.local_connectivity = LocalConnectivityEncoder(num_features, hidden_dim, embedding_dim)
        self.global_connectivity = GlobalConnectivityEncoder(
            embedding_dim, subgraph_size, edge_channels
        )

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Encode every snapshot.

        Args:
            graph: Input dynamic graph.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        return self.local_connectivity(graph) + self.global_connectivity(graph)


@BACKBONE_REGISTRY.register("stdgl")
class StdglBackbone(nn.Module):
    """Two temporal-aware encoders (shift, consistency); outputs one of them or their sum.

    Causal: both encoders only read snapshots <= t for row t.

    Args:
        num_features: Number of node features.
        output: "shift" (STDGL-s), "consistency" (STDGL-c) or "both" (STDGL-both, the sum).
        hidden_dim: Width of the first local connectivity layer.
        embedding_dim: Size of the node embeddings.
        subgraph_size: Number M of nodes per sub-graph of the global connectivity encoders.
        edge_channels: Number of cross-shaped edge convolution kernels.

    Raises:
        ValueError: If `output` is not one of BACKBONE_OUTPUTS.
    """

    def __init__(
        self,
        num_features: int,
        output: str = "shift",
        hidden_dim: int = 128,
        embedding_dim: int = 128,
        subgraph_size: int = 64,
        edge_channels: int = 32,
    ) -> None:
        """Build the shift and consistency encoders (same architecture, separate weights)."""
        super().__init__()
        if output not in BACKBONE_OUTPUTS:
            raise ValueError(f"output must be one of {BACKBONE_OUTPUTS}, got '{output}'.")
        self.output = output
        self.embedding_dim = embedding_dim
        self.shift_encoder = TemporalAwareEncoder(
            num_features, hidden_dim, embedding_dim, subgraph_size, edge_channels
        )
        self.consistency_encoder = TemporalAwareEncoder(
            num_features, hidden_dim, embedding_dim, subgraph_size, edge_channels
        )

    def encode_shift_and_consistency(self, graph: DynamicGraph) -> tuple[Tensor, Tensor]:
        """Return the temporal shift and temporal consistency embeddings F_s and F_c.

        Args:
            graph: Input dynamic graph.

        Returns:
            Two float tensors of shape [num_snapshots, num_nodes, embedding_dim].
        """
        return self.shift_encoder(graph), self.consistency_encoder(graph)

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Return the embeddings selected by `output` at every snapshot.

        Args:
            graph: Input dynamic graph.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        if self.output == "shift":
            return self.shift_encoder(graph)
        if self.output == "consistency":
            return self.consistency_encoder(graph)
        shift_embeddings, consistency_embeddings = self.encode_shift_and_consistency(graph)
        return shift_embeddings + consistency_embeddings
