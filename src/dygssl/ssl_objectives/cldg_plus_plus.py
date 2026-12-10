"""CLDG++ objective: CLDG with a graph-diffusion (global) version of every timespan view.

CLDG++ (Xu, Peng, Shi, Hua, Dong, Wang, Chen, "Learning Dynamic Graph Representations through
Timespan View Contrasts", Neural Networks, https://arxiv.org/abs/2605.27063); reference code:
https://github.com/yimingxu24/CLDG (`CLDG++/main.py`, `CLDG++/models.py`). Timespan views are
sampled as in CLDG (`cldg.py`). Each view A also gets a global version, whose weighted edges are
a diffusion matrix S of A: Personalized PageRank (Eq. 6) or the heat kernel (Eq. 7),

    S_ppr = alpha (I - (1 - alpha) D^-1/2 A D^-1/2)^-1          S_heat = exp(t A D^-1 - t)

Local embeddings z_l come from A, through the local encoder of the `cldg_plus_plus` backbone
and a local projection head, and global embeddings z_g from S, through its global encoder and a
global projection head (Eq. 8-10). For every pair of views
(q, k), InfoNCE (Eq. 12) is applied local-local (z_l^q, z_l^k), global-global (z_g^q, z_g^k)
and local-global inside each view, (z_l^q, z_g^q) and (z_l^k, z_g^k) (Eq. 11).

Deviations from the paper (and, where it differs from the paper, from the reference code):
    - Every deviation of `cldg.py` on the sampling strategy, timespan views, node features,
      shared nodes, the pretraining loop and evaluation. In particular the random sampling
      strategy, which the paper uses on two datasets, is not available.
    - Only the `cldg_plus_plus` backbone is compatible: it holds the two encoders.
    - The two encoders are `per_snapshot_gcn` backbones, not ports of the reference encoder
      (see `backbones/cldg_plus_plus.py`).
    - Each projection head is one Linear, l2 normalisation and LeakyReLU, as in Eq. 10. The
      paper does not say whether the local and global embeddings share it; here each has its
      own, as in the reference code, where this block ends each encoder.
    - S is computed, as in the reference code, on the sub-graph induced by a sampled
      neighbourhood of the contrasted nodes: at most `diffusion_fanouts[0]` neighbours of each
      contrasted node, then at most `diffusion_fanouts[1]` neighbours of each of those nodes,
      and so on. It is dense on the sub-graph, so its cost is cubic in the neighbourhood size.
      The reference code builds one diffusion graph per encoder layer (the layer's sampled
      block); here one graph serves every layer: S on the whole neighbourhood, restricted, as
      in the first layer of the reference code, to the edges that point to a node of all but
      the last hop. The second layer therefore reuses the values of S computed on the whole
      neighbourhood (the reference code recomputes S on the nodes of all but the last hop) and
      also aggregates from the nodes of the last hop. The nodes outside the neighbourhood have
      no edge in the global version.
    - Neighbours are drawn along the edges as stored (out-edges), and the neighbourhood has no
      size limit.
    - A is binary with one self-loop per node for the diffusion (edge weights are ignored) and
      its edges are used as stored, without making them bidirected. The reference code adds a
      self-loop to a graph that already has one, so its diagonal is 2.
    - The heat kernel is the matrix exponential of Eq. 7; the reference code takes the
      exponential of each entry.
    - As in the reference code and unlike Eq. 11, each unordered pair of views counts once, and
      the global-global term and each local-global term weigh half of the local-local term.
    - Not ported: the anomaly discriminator used at inference (Eq. 13 and 14).
"""

from dataclasses import replace
from itertools import combinations

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch_geometric.utils import subgraph

from dygssl.backbones.cldg_plus_plus import CldgPlusPlusBackbone
from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import SSL_OBJECTIVE_REGISTRY
from dygssl.ssl_objectives.cldg import (
    LEAKY_RELU_SLOPE,
    check_view_sampling,
    draw_shared_node_batch,
    sample_timespan_views,
    symmetric_info_nce_loss,
)
from dygssl.ssl_objectives.protocol import SSLLossOutput, SSLMethodTaxonomy

DIFFUSION_KINDS = ("ppr", "heat")


@SSL_OBJECTIVE_REGISTRY.register("cldg_plus_plus")
class CldgPlusPlusObjective(nn.Module):
    """InfoNCE between local and global (diffusion) embeddings of nodes across timespan views.

    Args:
        embedding_dim: Size of the backbone's node embeddings.
        num_timespans: View timespan factor s; a view covers 1/s of the time axis.
        num_views: Number v of timespans drawn per step, at most s.
        temperature: Temperature tau of the InfoNCE loss.
        node_batch_size: Maximum number N of shared nodes contrasted per step.
        diffusion: "ppr" (Personalized PageRank) or "heat" (heat kernel).
        teleport_probability: alpha of the Personalized PageRank.
        diffusion_time: t of the heat kernel.
        diffusion_fanouts: Per hop, the maximum number of neighbours drawn for each node of the
            sub-graph the diffusion runs on (one hop per layer of the encoders).

    Raises:
        ValueError: If the diffusion is unknown, or if `num_views` is below 2 or above
            `num_timespans`.
    """

    taxonomy = SSLMethodTaxonomy(
        family="contrastive",
        native_graph_type="continuous_time",
        view_or_target_construction=(
            "several timespans of the dynamic graph, each merged into one static graph and "
            "its graph-diffusion version; the same node is a positive pair across timespans "
            "and across the two versions of a timespan"
        ),
        collapse_prevention="negatives (the other nodes of the batch)",
        paper="Xu et al., CLDG++, Neural Networks 2026",
    )
    compatible_backbones = ("cldg_plus_plus",)

    def __init__(
        self,
        embedding_dim: int,
        num_timespans: int = 4,
        num_views: int = 2,
        temperature: float = 0.07,
        node_batch_size: int = 256,
        diffusion: str = "ppr",
        teleport_probability: float = 0.2,
        diffusion_time: float = 10.0,
        diffusion_fanouts: tuple[int, ...] = (20, 20),
    ) -> None:
        """Check the parameters and create the local and global projection heads."""
        super().__init__()
        check_view_sampling(num_timespans, num_views)
        if diffusion not in DIFFUSION_KINDS:
            raise ValueError(f"Unknown diffusion '{diffusion}'; available: {DIFFUSION_KINDS}.")
        self.num_timespans = num_timespans
        self.num_views = num_views
        self.temperature = temperature
        self.node_batch_size = node_batch_size
        self.diffusion = diffusion
        self.teleport_probability = teleport_probability
        self.diffusion_time = diffusion_time
        self.diffusion_fanouts = tuple(diffusion_fanouts)
        self.local_projection = nn.Linear(embedding_dim, embedding_dim)
        self.global_projection = nn.Linear(embedding_dim, embedding_dim)

    def compute_loss(
        self, backbone: CldgPlusPlusBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> SSLLossOutput:
        """Sample timespan views, embed them and their diffusion versions, contrast shared nodes.

        Args:
            backbone: The `cldg_plus_plus` backbone being pretrained.
            graph: Training-period graph (or validation snapshots, for model selection).
            generator: Source of the timespan, node and diffusion sub-graph draws.

        Returns:
            The loss, summed over the pairs of views, its three terms and the number of
            contrasted nodes.
        """
        views = sample_timespan_views(graph, self.num_timespans, self.num_views, generator)
        node_batch = draw_shared_node_batch(views, self.node_batch_size, generator)
        local_embeddings, global_embeddings = [], []
        for view in views:
            global_view = self.build_global_view(view, node_batch, generator)
            local_embeddings.append(project(backbone(view)[-1][node_batch], self.local_projection))
            global_embeddings.append(
                project(backbone.encode_global(global_view)[-1][node_batch], self.global_projection)
            )
        loss_terms = self.contrast_views(local_embeddings, global_embeddings)
        return SSLLossOutput(
            loss=sum(loss_terms.values()),
            logged_values={
                **{name: term.item() for name, term in loss_terms.items()},
                "num_contrasted_nodes": float(node_batch.numel()),
            },
        )

    def build_global_view(
        self, view: DynamicGraph, node_batch: Tensor, generator: torch.Generator
    ) -> DynamicGraph:
        """Return the global version of `view`, with this objective's diffusion parameters."""
        diffusion_nodes, num_target_nodes = draw_diffusion_nodes(
            view.snapshots[0].edge_index, node_batch, self.diffusion_fanouts, generator
        )
        return build_diffusion_view(
            view,
            diffusion_nodes,
            num_target_nodes,
            self.diffusion,
            self.teleport_probability,
            self.diffusion_time,
        )

    def contrast_views(
        self, local_embeddings: list[Tensor], global_embeddings: list[Tensor]
    ) -> dict[str, Tensor]:
        """Sum the three contrastive terms over the pairs of views, weighted as the reference code.

        Args:
            local_embeddings: Per view, float tensor of shape [num_contrasted_nodes, embedding_dim].
            global_embeddings: Per view, float tensor of the same shape.

        Returns:
            The scalar terms "loss_local_local", "loss_local_global" and "loss_global_global".
        """
        # The embedding term keeps the loss attached to the backbone when no node is shared.
        attached_zero = 0.0 * (local_embeddings[0].sum() + global_embeddings[0].sum())
        loss_terms = {
            name: attached_zero
            for name in ("loss_local_local", "loss_local_global", "loss_global_global")
        }
        if local_embeddings[0].shape[0] == 0:
            return loss_terms
        for first_view, second_view in combinations(range(len(local_embeddings)), 2):
            loss_terms["loss_local_local"] = loss_terms["loss_local_local"] + self.info_nce(
                local_embeddings[first_view], local_embeddings[second_view]
            )
            loss_terms["loss_global_global"] = loss_terms["loss_global_global"] + 0.5 * (
                self.info_nce(global_embeddings[first_view], global_embeddings[second_view])
            )
            for view_index in (first_view, second_view):
                loss_terms["loss_local_global"] = loss_terms["loss_local_global"] + 0.5 * (
                    self.info_nce(local_embeddings[view_index], global_embeddings[view_index])
                )
        return loss_terms

    def info_nce(self, first_embeddings: Tensor, second_embeddings: Tensor) -> Tensor:
        """Symmetric InfoNCE (Eq. 12) at this objective's temperature."""
        return symmetric_info_nce_loss(first_embeddings, second_embeddings, self.temperature)

    def after_optimizer_step(self, backbone: DynamicGraphBackbone) -> None:
        """Do nothing: the objective has no state to update.

        Args:
            backbone: Encoder being pretrained.
        """


def project(node_embeddings: Tensor, projection: nn.Linear) -> Tensor:
    """Apply a linear layer, l2 normalisation and LeakyReLU (Eq. 10).

    Args:
        node_embeddings: Float tensor of shape [num_nodes, embedding_dim].
        projection: Linear layer from embedding_dim to embedding_dim.

    Returns:
        Float tensor of shape [num_nodes, embedding_dim], rows of norm at most 1.
    """
    return functional.leaky_relu(
        functional.normalize(projection(node_embeddings), dim=1), LEAKY_RELU_SLOPE
    )


def draw_diffusion_nodes(
    edge_index: Tensor, node_batch: Tensor, fanouts: tuple[int, ...], generator: torch.Generator
) -> tuple[Tensor, int]:
    """Return the contrasted nodes followed, hop after hop, by sampled neighbours.

    Hop h adds at most `fanouts[h]` neighbours of every node gathered so far, as the neighbour
    sampler of the reference code does.

    Args:
        edge_index: Long tensor of shape [2, num_edges]; edges of the view.
        node_batch: Long tensor of shape [num_contrasted_nodes].
        fanouts: Maximum number of neighbours drawn per node, for each hop.
        generator: Source of the draws.

    Returns:
        A long tensor of shape [num_diffusion_nodes] without repeated nodes, which starts with
        `node_batch`, and the number of its leading nodes gathered before the last hop.
    """
    diffusion_nodes, num_nodes_before_last_hop = node_batch, node_batch.numel()
    for fanout in fanouts:
        num_nodes_before_last_hop = diffusion_nodes.numel()
        neighbours = sample_neighbours(edge_index, diffusion_nodes, fanout, generator).unique()
        new_nodes = neighbours[~torch.isin(neighbours, diffusion_nodes)]
        diffusion_nodes = torch.cat([diffusion_nodes, new_nodes])
    return diffusion_nodes, num_nodes_before_last_hop


def sample_neighbours(
    edge_index: Tensor, nodes: Tensor, fanout: int, generator: torch.Generator
) -> Tensor:
    """Draw, without replacement, at most `fanout` out-edges of each node and return their ends.

    Args:
        edge_index: Long tensor of shape [2, num_edges].
        nodes: Long tensor of shape [num_nodes_to_expand].
        fanout: Maximum number of edges drawn per node.
        generator: Source of the draw.

    Returns:
        Long tensor of shape [num_drawn_edges]: the target of every drawn edge.
    """
    sources, targets = edge_index[:, torch.isin(edge_index[0], nodes)]
    # A random order of the edges, then grouped by source: the first `fanout` of a group are a
    # uniform draw among the edges of that source.
    random_order = torch.randperm(sources.numel(), generator=generator).to(sources.device)
    sources, targets = sources[random_order], targets[random_order]
    sources, grouped_order = torch.sort(sources, stable=True)
    _, group_sizes = torch.unique_consecutive(sources, return_counts=True)
    group_starts = torch.cumsum(group_sizes, dim=0) - group_sizes
    position_in_group = torch.arange(
        sources.numel(), device=sources.device
    ) - group_starts.repeat_interleave(group_sizes)
    return targets[grouped_order][position_in_group < fanout]


def build_diffusion_view(
    view: DynamicGraph,
    diffusion_nodes: Tensor,
    num_target_nodes: int,
    diffusion: str,
    teleport_probability: float,
    diffusion_time: float,
) -> DynamicGraph:
    """Replace the edges of a one-snapshot view by a diffusion matrix of one of its sub-graphs.

    The diffusion matrix S is the one of the sub-graph that `diffusion_nodes` induce in `view`.
    The result has an edge of weight S[i, j] from diffusion node i to diffusion node j, for
    every i and for the first `num_target_nodes` j. Node features and active nodes are kept.

    Args:
        view: One-snapshot view; not modified.
        diffusion_nodes: Long tensor of shape [num_diffusion_nodes], without repeated nodes.
        num_target_nodes: Number of leading diffusion nodes that receive edges.
        diffusion: "ppr" or "heat".
        teleport_probability: alpha of the Personalized PageRank.
        diffusion_time: t of the heat kernel.

    Returns:
        A new one-snapshot DynamicGraph with num_diffusion_nodes * num_target_nodes weighted
        edges.
    """
    view_snapshot = view.snapshots[0]
    num_diffusion_nodes = diffusion_nodes.numel()
    subgraph_edge_index, _ = subgraph(
        diffusion_nodes, view_snapshot.edge_index, relabel_nodes=True, num_nodes=view.num_nodes
    )
    adjacency = torch.zeros(num_diffusion_nodes, num_diffusion_nodes, device=diffusion_nodes.device)
    adjacency[subgraph_edge_index[0], subgraph_edge_index[1]] = 1.0
    adjacency.fill_diagonal_(1.0)
    if diffusion == "ppr":
        diffusion_matrix = personalized_pagerank_matrix(adjacency, teleport_probability)
    else:
        diffusion_matrix = heat_kernel_matrix(adjacency, diffusion_time)
    edge_weight = diffusion_matrix[:, :num_target_nodes].flatten()
    global_snapshot = replace(
        view_snapshot,
        edge_index=torch.stack(
            [
                diffusion_nodes.repeat_interleave(num_target_nodes),
                diffusion_nodes[:num_target_nodes].repeat(num_diffusion_nodes),
            ]
        ),
        edge_weight=edge_weight.to(view_snapshot.node_features.dtype),
    )
    return replace(view, snapshots=[global_snapshot])


def personalized_pagerank_matrix(adjacency: Tensor, teleport_probability: float) -> Tensor:
    """Closed-form Personalized PageRank, alpha (I - (1 - alpha) D^-1/2 A D^-1/2)^-1 (Eq. 6).

    Args:
        adjacency: Float tensor of shape [num_nodes, num_nodes], with self-loops.
        teleport_probability: alpha, in (0, 1].

    Returns:
        Float tensor of shape [num_nodes, num_nodes].
    """
    inverse_sqrt_degrees = adjacency.sum(dim=1).rsqrt()
    normalized_adjacency = inverse_sqrt_degrees[:, None] * adjacency * inverse_sqrt_degrees[None]
    identity = torch.eye(adjacency.shape[0], device=adjacency.device)
    return teleport_probability * torch.linalg.inv(
        identity - (1 - teleport_probability) * normalized_adjacency
    )


def heat_kernel_matrix(adjacency: Tensor, diffusion_time: float) -> Tensor:
    """Heat kernel, the matrix exponential exp(t A D^-1 - t) (Eq. 7).

    Args:
        adjacency: Float tensor of shape [num_nodes, num_nodes], with self-loops.
        diffusion_time: t.

    Returns:
        Float tensor of shape [num_nodes, num_nodes].
    """
    identity = torch.eye(adjacency.shape[0], device=adjacency.device)
    transition = adjacency / adjacency.sum(dim=1)[None]
    return torch.linalg.matrix_exp(diffusion_time * (transition - identity))
