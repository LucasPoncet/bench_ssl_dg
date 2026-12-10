"""CLDG objective: contrast the same node across timespan views of the dynamic graph.

CLDG (Xu, Shi, Ma, Dong, Zhou, Zheng, "CLDG: Contrastive Learning on Dynamic Graphs", ICDE 2023,
https://arxiv.org/abs/2412.14451); reference code: https://github.com/yimingxu24/CLDG
(`CLDG/main.py`, `CLDG/models.py`, `CLDG/utils.py`). The extended version (Xu et al., "Learning
Dynamic Graph Representations through Timespan View Contrasts", Neural Networks,
https://arxiv.org/abs/2605.27063) defines CLDG as the local loss alone; its CLDG++ variant is in
`cldg_plus_plus.py`.

The method assumes temporal translation invariance: a node keeps its semantics over time. Each
step cuts the time axis into s disjoint timespans, draws v of them (the sequential sampling
strategy, Eq. 1-2), and merges the edges of each drawn timespan into one static graph, the view.
A shared encoder and a shared projection head embed every view, N nodes are drawn among the
nodes shared by all views, and the local (node-level) InfoNCE loss is minimised for every pair
of views (q, k) (Eq. 9 and 11):

    L_i = - log( exp(z_i^q . z_i^k / tau) / sum_j exp(z_i^q . z_j^k / tau) )

Deviations from the paper (and, where it differs from the paper, from the reference code):
    - Only the sequential sampling strategy is ported: it is the one the papers use for most
      datasets. The random, high-overlap and low-overlap strategies (Eq. 3-5) are not.
    - Time is discrete (A6). The time axis is [0, num_snapshots] and snapshot t covers
      [t, t + 1); a view merges every snapshot that intersects its timespan, so two views can
      share a boundary snapshot when num_snapshots is not a multiple of s.
    - Since s is a fraction of the time axis, views are shorter on the validation graph of the
      shared pretraining loop (a few snapshots) than on the training graph.
    - A view is given to the backbone as a one-snapshot DynamicGraph, so that any backbone can
      encode it; a temporal backbone therefore sees no history during pretraining. An edge
      weight of the view is the mean over the snapshots that contain the edge (the reference
      code has no edge weights).
    - The node features of a view are the mean of the dataset's node features over the merged
      snapshots, zeros of inactive snapshots included. The paper does not say what the features
      are; the reference code ignores dataset features and uses a sinusoidal encoding of the
      node index, the same in every view.
    - Edges are merged as stored: making them bidirected and adding self-loops, done in the
      reference code, is left to the dataset and the backbone.
    - The encoder is the backbone passed in, without the Linear, l2 normalisation and LeakyReLU
      that end the reference encoder (`GraphConvModel`). Full batch, no neighbour sampling (A8).
    - The projection head has two layers, as in the ICDE paper and the reference code; the
      extended version describes a single layer.
    - The global loss of the ICDE paper, between a node and the readout of its neighbours (Eq. 7,
      10 and 12), is not ported; it is neither in the reference code nor in the extended version.
    - As in the reference code and unlike Eq. 11, the loss is a mean over the N nodes, and each
      unordered pair of views counts once, averaged over its two directions. Also as in the
      reference code, the projection head applies LeakyReLU after the l2 normalisation, so z is
      not exactly of unit norm.
    - "Shared" nodes are the nodes active in every view. The reference code ends up drawing from
      all nodes, because it adds a self-loop to every node before listing the nodes of a view.
      If fewer than N nodes are shared, all of them are used (the reference code fails).
"""

from dataclasses import replace
from itertools import combinations

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch_geometric.utils import coalesce

from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph, GraphSnapshot
from dygssl.registry import SSL_OBJECTIVE_REGISTRY
from dygssl.ssl_objectives.protocol import SSLLossOutput, SSLMethodTaxonomy

LEAKY_RELU_SLOPE = 0.2


@SSL_OBJECTIVE_REGISTRY.register("cldg")
class CldgObjective(nn.Module):
    """Symmetric InfoNCE between the embeddings of the same nodes in different timespan views.

    Args:
        embedding_dim: Size of the backbone's node embeddings.
        num_timespans: View timespan factor s; a view covers 1/s of the time axis.
        num_views: Number v of timespans drawn per step, at most s.
        temperature: Temperature tau of the InfoNCE loss.
        node_batch_size: Maximum number N of shared nodes contrasted per step.

    Raises:
        ValueError: If `num_views` is below 2 or above `num_timespans`.
    """

    taxonomy = SSLMethodTaxonomy(
        family="contrastive",
        native_graph_type="continuous_time",
        view_or_target_construction=(
            "several timespans of the dynamic graph, each merged into one static graph; "
            "the same node in two timespans is a positive pair"
        ),
        collapse_prevention="negatives (the other nodes of the batch)",
        paper="Xu et al., CLDG, ICDE 2023",
    )
    compatible_backbones = None

    def __init__(
        self,
        embedding_dim: int,
        num_timespans: int = 4,
        num_views: int = 2,
        temperature: float = 0.07,
        node_batch_size: int = 256,
    ) -> None:
        """Check the view sampling parameters and create the projection head."""
        super().__init__()
        check_view_sampling(num_timespans, num_views)
        self.num_timespans = num_timespans
        self.num_views = num_views
        self.temperature = temperature
        self.node_batch_size = node_batch_size
        self.projection_head = CldgProjectionHead(embedding_dim)

    def compute_loss(
        self, backbone: DynamicGraphBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> SSLLossOutput:
        """Sample timespan views, embed them and contrast their shared nodes.

        Args:
            backbone: Encoder being pretrained.
            graph: Training-period graph (or validation snapshots, for model selection).
            generator: Source of the timespan and node draws.

        Returns:
            The loss, summed over the pairs of views, and the number of contrasted nodes.
        """
        views = sample_timespan_views(graph, self.num_timespans, self.num_views, generator)
        node_batch = draw_shared_node_batch(views, self.node_batch_size, generator)
        view_embeddings = [self.projection_head(backbone(view)[-1]) for view in views]
        # The embedding term keeps the loss attached to the backbone when no node is shared.
        loss = 0.0 * view_embeddings[0].sum()
        if node_batch.numel() > 0:
            for first_view, second_view in combinations(view_embeddings, 2):
                loss = loss + symmetric_info_nce_loss(
                    first_view[node_batch], second_view[node_batch], self.temperature
                )
        return SSLLossOutput(
            loss=loss, logged_values={"num_contrasted_nodes": float(node_batch.numel())}
        )

    def after_optimizer_step(self, backbone: DynamicGraphBackbone) -> None:
        """Do nothing: the objective has no state to update.

        Args:
            backbone: Encoder being pretrained.
        """


class CldgProjectionHead(nn.Module):
    """Two linear layers, each followed by l2 normalisation and LeakyReLU (Fig. 4).

    Port of `MLPLinear` in the reference code.

    Args:
        embedding_dim: Size of the input and of the output.
    """

    def __init__(self, embedding_dim: int) -> None:
        """Create the two linear layers."""
        super().__init__()
        self.first_layer = nn.Linear(embedding_dim, embedding_dim)
        self.second_layer = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, node_embeddings: Tensor) -> Tensor:
        """Project node embeddings into the space of the contrastive loss.

        Args:
            node_embeddings: Float tensor of shape [num_nodes, embedding_dim].

        Returns:
            Float tensor of shape [num_nodes, embedding_dim], rows of norm at most 1.
        """
        hidden = functional.leaky_relu(
            functional.normalize(self.first_layer(node_embeddings), dim=1), LEAKY_RELU_SLOPE
        )
        return functional.leaky_relu(
            functional.normalize(self.second_layer(hidden), dim=1), LEAKY_RELU_SLOPE
        )


def check_view_sampling(num_timespans: int, num_views: int) -> None:
    """Raise if `num_views` distinct timespans cannot be drawn among `num_timespans`.

    Args:
        num_timespans: View timespan factor s.
        num_views: Number v of views.

    Raises:
        ValueError: If `num_views` is below 2 or above `num_timespans`.
    """
    if not 2 <= num_views <= num_timespans:
        raise ValueError(
            f"CLDG needs 2 <= num_views <= num_timespans, got num_views={num_views} and "
            f"num_timespans={num_timespans}."
        )


def sample_timespan_views(
    graph: DynamicGraph, num_timespans: int, num_views: int, generator: torch.Generator
) -> list[DynamicGraph]:
    """Draw `num_views` of the `num_timespans` timespans and merge each into a one-snapshot view.

    Sequential sampling strategy of the paper (Eq. 1-2), `sampling_layer` in the reference code:
    the timespans are disjoint and drawn without replacement.

    Args:
        graph: Input graph; not modified.
        num_timespans: View timespan factor s.
        num_views: Number v of views, at most s.
        generator: Source of the draw.

    Returns:
        The views, each a DynamicGraph with a single snapshot.
    """
    drawn_timespans = torch.randperm(num_timespans, generator=generator)[:num_views].tolist()
    snapshot_ranges = [
        timespan_snapshot_range(timespan_index, num_timespans, len(graph.snapshots))
        for timespan_index in drawn_timespans
    ]
    return [build_timespan_view(graph, *snapshot_range) for snapshot_range in snapshot_ranges]


def draw_shared_node_batch(
    views: list[DynamicGraph], node_batch_size: int, generator: torch.Generator
) -> Tensor:
    """Draw at most `node_batch_size` nodes among the nodes active in every view.

    Args:
        views: One-snapshot views, from `sample_timespan_views`.
        node_batch_size: Maximum number of nodes drawn.
        generator: Source of the draw.

    Returns:
        Long tensor of shape [num_drawn_nodes], num_drawn_nodes <= node_batch_size.
    """
    is_shared_node = torch.stack([view.snapshots[0].active_node_mask for view in views]).all(dim=0)
    shared_nodes = is_shared_node.nonzero().squeeze(1)
    drawn_positions = torch.randperm(shared_nodes.numel(), generator=generator)
    return shared_nodes[drawn_positions[:node_batch_size].to(shared_nodes.device)]


def timespan_snapshot_range(
    timespan_index: int, num_timespans: int, num_snapshots: int
) -> tuple[int, int]:
    """Return the snapshots that intersect timespan `timespan_index` of the time axis.

    The time axis [0, num_snapshots] is cut into `num_timespans` timespans of equal length, and
    snapshot t covers [t, t + 1). At least one snapshot is returned.

    Args:
        timespan_index: Index of the timespan, in [0, num_timespans - 1].
        num_timespans: View timespan factor s.
        num_snapshots: Number of snapshots of the graph.

    Returns:
        The index of the first snapshot and the index after the last one.
    """
    first_snapshot = timespan_index * num_snapshots // num_timespans
    end_snapshot = -(-(timespan_index + 1) * num_snapshots // num_timespans)
    return first_snapshot, end_snapshot


def build_timespan_view(
    graph: DynamicGraph, first_snapshot: int, end_snapshot: int
) -> DynamicGraph:
    """Merge snapshots first_snapshot..end_snapshot - 1 into a graph with one static snapshot.

    The view has the union of the edges (an edge weight is its mean over the snapshots that
    contain the edge), the mean of the node features, and the nodes active in any of the
    snapshots. It has no labels and no node values.

    Args:
        graph: Input graph; not modified.
        first_snapshot: Index of the first merged snapshot.
        end_snapshot: Index after the last merged snapshot.

    Returns:
        A new DynamicGraph with a single snapshot.
    """
    snapshots = graph.snapshots[first_snapshot:end_snapshot]
    edge_weight = None
    if snapshots[0].edge_weight is not None:
        edge_weight = torch.cat([snapshot.edge_weight for snapshot in snapshots])
    edge_index, edge_weight = coalesce(
        torch.cat([snapshot.edge_index for snapshot in snapshots], dim=1),
        edge_weight,
        num_nodes=graph.num_nodes,
        reduce="mean",
    )
    view_snapshot = GraphSnapshot(
        edge_index=edge_index,
        edge_weight=edge_weight,
        node_features=torch.stack([snapshot.node_features for snapshot in snapshots]).mean(dim=0),
        active_node_mask=torch.stack([snapshot.active_node_mask for snapshot in snapshots]).any(
            dim=0
        ),
        node_labels=None,
        node_values=None,
    )
    return replace(graph, snapshots=[view_snapshot])


def symmetric_info_nce_loss(
    first_embeddings: Tensor, second_embeddings: Tensor, temperature: float
) -> Tensor:
    """InfoNCE between two views of the same nodes, averaged over the two directions (Eq. 9).

    Row i of each input is node i: (i, i) is the positive pair, (i, j != i) are the negatives.

    Args:
        first_embeddings: Float tensor of shape [num_nodes, embedding_dim].
        second_embeddings: Float tensor of shape [num_nodes, embedding_dim].
        temperature: Temperature tau.

    Returns:
        Scalar float tensor: the mean over the nodes.
    """
    similarities = first_embeddings @ second_embeddings.T / temperature
    node_positions = torch.arange(similarities.shape[0], device=similarities.device)
    return (
        functional.cross_entropy(similarities, node_positions)
        + functional.cross_entropy(similarities.T, node_positions)
    ) / 2
