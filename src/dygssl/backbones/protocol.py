"""Protocol for backbones (encoders) that map a dynamic graph to node embeddings over time."""

from typing import Protocol

from torch import Tensor

from dygssl.dynamic_graph import DynamicGraph


class DynamicGraphBackbone(Protocol):
    """Encoder of a dynamic graph. Implementations subclass `torch.nn.Module`.

    Invariants:
        - `forward` returns a float tensor of shape [num_snapshots, num_nodes, embedding_dim]
          with finite values.
        - Causality: row t depends only on snapshots <= t (changing snapshot t + 1 leaves
          rows <= t unchanged).
        - Runs full-batch over all snapshots (assumption A8).

    Attributes:
        embedding_dim: Size d of each node embedding.
    """

    embedding_dim: int

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Compute node embeddings at every time step.

        Args:
            graph: Input dynamic graph.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        ...
