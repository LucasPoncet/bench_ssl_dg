"""CLDG++ backbone: a local and a global per-snapshot GCN with separate weights.

CLDG++ (Xu, Peng, Shi, Hua, Dong, Wang, Chen, "Learning Dynamic Graph Representations through
Timespan View Contrasts", Neural Networks, https://arxiv.org/abs/2605.27063); reference code:
https://github.com/yimingxu24/CLDG (`CLDG++/main.py`, `CLDG++/models.py`). The local encoder
f_l encodes a graph from its adjacency matrix (Eq. 8) and the global encoder f_g, which has the
same architecture and its own weights, encodes it from a diffusion matrix (Eq. 9). Both are
`per_snapshot_gcn` backbones, so that CLDG++ is compared with the other methods on the same
encoder. `forward` returns the local embeddings, the ones the reference code evaluates; the
global encoder is only used by the `cldg_plus_plus` objective, through `encode_global`.

Deviations from the paper (and, where it differs from the paper, from the reference code):
    - Each encoder is the benchmark's `per_snapshot_gcn` (graph convolution, GELU, graph
      convolution), not a port of the reference encoder (`GraphConvModel`: ReLU after both
      graph convolutions, then Linear, l2 normalisation and LeakyReLU). That last block is the
      projection head of the paper (Eq. 10); it is in the `cldg_plus_plus` objective, so the
      evaluated embeddings are taken before it, while the reference code takes them after it.
    - Each snapshot is encoded on its own, full batch (A8); the reference code encodes one
      static graph (a timespan) with neighbour sampling.
    - Node features are the dataset's; the reference code uses a sinusoidal encoding of the
      node index (see `ssl_objectives/cldg.py`).
"""

from torch import Tensor, nn

from dygssl.backbones.per_snapshot_gcn import PerSnapshotGCN
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import BACKBONE_REGISTRY


@BACKBONE_REGISTRY.register("cldg_plus_plus")
class CldgPlusPlusBackbone(nn.Module):
    """Local and global per-snapshot GCNs with separate weights; no memory across time.

    Row t of the output only depends on snapshot t, so the backbone is causal.

    Args:
        num_features: Number of node features.
        hidden_dim: Width of the first GCN layer of each encoder.
        embedding_dim: Size of the node embeddings.
    """

    def __init__(self, num_features: int, hidden_dim: int = 128, embedding_dim: int = 128) -> None:
        """Create the two encoders."""
        super().__init__()
        self.embedding_dim = embedding_dim
        self.local_encoder = PerSnapshotGCN(num_features, hidden_dim, embedding_dim)
        self.global_encoder = PerSnapshotGCN(num_features, hidden_dim, embedding_dim)

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Encode every snapshot with the local encoder.

        Args:
            graph: Input dynamic graph.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        return self.local_encoder(graph)

    def encode_global(self, graph: DynamicGraph) -> Tensor:
        """Encode every snapshot with the global encoder.

        Args:
            graph: Dynamic graph whose weighted edges are a diffusion matrix.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        return self.global_encoder(graph)
