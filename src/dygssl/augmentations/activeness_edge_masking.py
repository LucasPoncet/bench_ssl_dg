"""Activeness-aware edge masking: the self-supervised view of MaskDGNN.

MaskDGNN (He, Li, Zhao, Liu, He, Yu, "MaskDGNN: Self-Supervised Dynamic Graph Neural Networks
with Activeness-aware Temporal Masking", IJCAI 2025, https://www.ijcai.org/proceedings/2025/0322),
section 4.1; reference code: https://github.com/sigma-ouc/2025IJCAI-MaskDGNN (`dataset_prep.py`,
`main.py: mask_edge_new`). In each snapshot, every node gets an activeness score

    A = alpha * D + (1 - alpha) * S,  alpha = 0.7                                       (Eq. 5)

where D measures how much the node's neighbourhood changed since the previous snapshot (Eq. 2-3)
and S is its PageRank (Eq. 4). An edge (i, j) is masked with probability

    p_hat = min(p_ij * floor(num_edges * mask_ratio) / sum(p), 1),  p_ij = 1 - mean(A_i, A_j)
                                                                                      (Eq. 6-7)

so that edges between low-activeness nodes are masked more often and about `mask_ratio` of the
edges are masked. The augmentation returns the graph of retained edges.

Deviations from the paper:
    - Eq. 8 as printed keeps an edge when the Bernoulli draw of probability p_hat succeeds,
      which contradicts Eq. 6-7 and the text; like the reference code, we mask it.
    - The paper does not say how D and S are scaled before Eq. 5, nor what D is in the first
      snapshot. We follow the reference code: each score is clipped and divided by its maximum
      (`clip_top_scores_and_scale`), D is capped at 200, D = 0.5 in the first snapshot, PageRank
      runs on the nodes that have an edge, and "node not in G^{t-1}" means "no edge at t - 1".
    - An undirected edge stored in both directions is masked as one edge, so that the retained
      direction cannot reveal the masked one (the reference code draws each direction alone).
    - The mask is redrawn at every call with the given generator; the reference code draws it
      once, before training, with the global RNG.
    - The reference code scores the whole timeline in one pass, so only the first snapshot of
      the dataset gets D = 0.5. Here the first snapshot of the graph passed in gets it, which
      also covers the first context snapshot prepended to the validation graph. The snapshots
      of the validation period themselves keep their true predecessor.
"""

from dataclasses import replace

import torch
from torch import Tensor
from torch_geometric.utils import remove_self_loops, to_undirected

from dygssl.dynamic_graph import DynamicGraph, GraphSnapshot
from dygssl.registry import AUGMENTATION_REGISTRY

DYNAMICS_WEIGHT = 0.7  # alpha (Eq. 5)
DYNAMICS_SCALE_LAMBDA = 1.0
PREVIOUS_DEGREE_OFFSET_ETA = 2.0
NEW_NODE_OFFSET_GAMMA = -0.5
MAX_DYNAMICS_SCORE = 200.0
FIRST_SNAPSHOT_DYNAMICS_SCORE = 0.5
PAGERANK_DAMPING = 0.85
PAGERANK_MAX_ITERATIONS = 100
PAGERANK_TOLERANCE = 1e-6
NUM_SCORE_BINS = 10
MAX_OUTLIER_FRACTION = 0.05
MAX_NUM_EDGES_LEFT_UNMASKED = 10


@AUGMENTATION_REGISTRY.register("activeness_edge_masking")
class ActivenessEdgeMasking:
    """Mask the edges between low-activeness nodes in every snapshot.

    Args:
        mask_ratio: Expected fraction p of the edges masked in each snapshot.
    """

    def __init__(self, mask_ratio: float = 0.2) -> None:
        """Store the mask ratio."""
        self.mask_ratio = mask_ratio

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Return the graph of retained edges.

        Args:
            graph: Input graph; not modified.
            generator: Source of the mask draws.

        Returns:
            A new DynamicGraph whose snapshots keep only the unmasked edges.
        """
        retained_snapshots = []
        previous_edge_index = None
        for snapshot in graph.snapshots:
            activeness_scores = compute_node_activeness_scores(
                snapshot.edge_index, previous_edge_index, graph.num_nodes
            )
            retained_snapshots.append(
                mask_low_activeness_edges(
                    snapshot, activeness_scores, graph.num_nodes, self.mask_ratio, generator
                )
            )
            previous_edge_index = snapshot.edge_index
        return replace(graph, snapshots=retained_snapshots)


def mask_low_activeness_edges(
    snapshot: GraphSnapshot,
    activeness_scores: Tensor,
    num_nodes: int,
    mask_ratio: float,
    generator: torch.Generator,
) -> GraphSnapshot:
    """Remove about `mask_ratio` of the snapshot's edges, preferring low-activeness ones (Eq. 6-8).

    Both directions of an undirected edge are masked together; self-loops are never masked.
    As in the reference code, a snapshot with at most MAX_NUM_EDGES_LEFT_UNMASKED stored edges
    is returned unchanged.

    Args:
        snapshot: Input snapshot; not modified.
        activeness_scores: Float tensor of shape [num_nodes] in [0, 1].
        num_nodes: Size of the global node set.
        mask_ratio: Expected fraction of the edges masked.
        generator: Source of the mask draws.

    Returns:
        A snapshot with the retained edges (and their weights); the other fields are shared.
    """
    if snapshot.edge_index.shape[1] <= MAX_NUM_EDGES_LEFT_UNMASKED:
        return snapshot
    pair_keys = undirected_pair_keys(snapshot.edge_index, num_nodes)
    unique_pair_keys, pair_of_edge = torch.unique(pair_keys, return_inverse=True)
    first_nodes, second_nodes = unique_pair_keys // num_nodes, unique_pair_keys % num_nodes
    is_maskable = first_nodes != second_nodes
    mean_activeness = (activeness_scores[first_nodes] + activeness_scores[second_nodes]) / 2
    raw_probabilities = (1 - mean_activeness) * is_maskable
    num_to_mask = int(is_maskable.sum() * mask_ratio)
    mask_probabilities = (
        raw_probabilities * num_to_mask / raw_probabilities.sum().clamp(min=1e-12)
    ).clamp(max=1)
    random_draws = torch.rand(unique_pair_keys.numel(), generator=generator)
    is_masked_pair = random_draws.to(mask_probabilities.device) < mask_probabilities
    is_retained_edge = ~is_masked_pair[pair_of_edge]
    return replace(
        snapshot,
        edge_index=snapshot.edge_index[:, is_retained_edge],
        edge_weight=None
        if snapshot.edge_weight is None
        else snapshot.edge_weight[is_retained_edge],
    )


def undirected_pair_keys(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Give (i, j) and (j, i) the same integer key: min(i, j) * num_nodes + max(i, j).

    Args:
        edge_index: Long tensor of shape [2, num_edges].
        num_nodes: Size of the global node set.

    Returns:
        Long tensor of shape [num_edges].
    """
    return edge_index.min(dim=0).values * num_nodes + edge_index.max(dim=0).values


def compute_node_activeness_scores(
    edge_index: Tensor, previous_edge_index: Tensor | None, num_nodes: int
) -> Tensor:
    """Compute the activeness score A = alpha * D + (1 - alpha) * S of every node (Eq. 5).

    D is the node dynamics score (Eq. 2) and S the node significance score (PageRank, Eq. 4).
    The paper does not say how the two are put on one scale; like the reference code, each is
    clipped and divided by its maximum over the connected nodes of the snapshot (see
    `clip_top_scores_and_scale`), so that A lies in [0, 1]. Nodes without an edge score 0.

    Args:
        edge_index: Long tensor of shape [2, num_edges_at_t]; edges of snapshot t.
        previous_edge_index: Long tensor of shape [2, num_edges_at_t_minus_1], or None for the
            first snapshot, where every connected node gets the dynamics score 0.5 (as in the
            reference code).
        num_nodes: Size of the global node set.

    Returns:
        Float tensor of shape [num_nodes] with values in [0, 1].
    """
    edge_index = to_undirected_without_self_loops(edge_index, num_nodes)
    is_connected = torch.bincount(edge_index[0], minlength=num_nodes) > 0
    dynamics_scores = torch.zeros(num_nodes, device=edge_index.device)
    significance_scores = torch.zeros(num_nodes, device=edge_index.device)
    if not is_connected.any():
        return dynamics_scores
    if previous_edge_index is None:
        dynamics_scores[is_connected] = FIRST_SNAPSHOT_DYNAMICS_SCORE
    else:
        previous_edge_index = to_undirected_without_self_loops(previous_edge_index, num_nodes)
        raw_dynamics_scores = compute_node_dynamics_scores(
            edge_index, previous_edge_index, num_nodes
        )
        dynamics_scores[is_connected] = clip_top_scores_and_scale(raw_dynamics_scores[is_connected])
    pagerank_scores = compute_pagerank_scores(edge_index, num_nodes)
    significance_scores[is_connected] = clip_top_scores_and_scale(pagerank_scores[is_connected])
    return DYNAMICS_WEIGHT * dynamics_scores + (1 - DYNAMICS_WEIGHT) * significance_scores


def to_undirected_without_self_loops(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Return the edges in both directions, without duplicates or self-loops.

    Args:
        edge_index: Long tensor of shape [2, num_edges].
        num_nodes: Size of the global node set.

    Returns:
        Long tensor of shape [2, num_undirected_edges * 2].
    """
    edge_index, _ = remove_self_loops(edge_index)
    return to_undirected(edge_index, num_nodes=num_nodes)


def count_changed_neighbors(
    edge_index: Tensor, previous_edge_index: Tensor, num_nodes: int
) -> Tensor:
    """Count, per node, the neighbours gained or lost since the previous snapshot (Eq. 3).

    This is the size of the symmetric difference of the node's two neighbour sets.

    Args:
        edge_index: Long tensor of shape [2, num_edges_at_t], from
            `to_undirected_without_self_loops`.
        previous_edge_index: Long tensor of shape [2, num_edges_at_t_minus_1], same format.
        num_nodes: Size of the global node set.

    Returns:
        Long tensor of shape [num_nodes].
    """
    edge_keys = edge_index[0] * num_nodes + edge_index[1]
    previous_edge_keys = previous_edge_index[0] * num_nodes + previous_edge_index[1]
    is_gained = ~torch.isin(edge_keys, previous_edge_keys)
    is_lost = ~torch.isin(previous_edge_keys, edge_keys)
    num_gained = torch.bincount(edge_index[0][is_gained], minlength=num_nodes)
    num_lost = torch.bincount(previous_edge_index[0][is_lost], minlength=num_nodes)
    return num_gained + num_lost


def compute_node_dynamics_scores(
    edge_index: Tensor, previous_edge_index: Tensor, num_nodes: int
) -> Tensor:
    """Compute the node dynamics score D of every node (Eq. 2), before scaling.

    With c the number of changed neighbours: D = lambda * c / sqrt(previous_degree + eta) for a
    node that had edges at t - 1, and D = lambda * c / sqrt(c + gamma) for a node that had none
    (the paper's "not in G^{t-1}", tested on the previous degree as in the reference code).
    D is capped at MAX_DYNAMICS_SCORE, as in the reference code.

    Args:
        edge_index: Long tensor of shape [2, num_edges_at_t], from
            `to_undirected_without_self_loops`.
        previous_edge_index: Long tensor of shape [2, num_edges_at_t_minus_1], same format.
        num_nodes: Size of the global node set.

    Returns:
        Float tensor of shape [num_nodes].
    """
    num_changed = count_changed_neighbors(edge_index, previous_edge_index, num_nodes).float()
    previous_degree = torch.bincount(previous_edge_index[0], minlength=num_nodes)
    # The clamp only acts when num_changed is 0 (gamma is negative), where the score is 0.
    new_node_scores = num_changed / (num_changed + NEW_NODE_OFFSET_GAMMA).clamp(min=0.5).sqrt()
    existing_node_scores = num_changed / (previous_degree + PREVIOUS_DEGREE_OFFSET_ETA).sqrt()
    dynamics_scores = torch.where(previous_degree == 0, new_node_scores, existing_node_scores)
    return (DYNAMICS_SCALE_LAMBDA * dynamics_scores).clamp(max=MAX_DYNAMICS_SCORE)


def compute_pagerank_scores(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Compute PageRank (Eq. 4) by power iteration on the connected nodes of one snapshot.

    Follows `networkx.pagerank`, which the reference code calls on the sub-graph of connected
    nodes: uniform start and teleport over these nodes, at most PAGERANK_MAX_ITERATIONS
    iterations, stopping when the total change is below num_connected * PAGERANK_TOLERANCE.

    Args:
        edge_index: Long tensor of shape [2, num_edges], from `to_undirected_without_self_loops`.
        num_nodes: Size of the global node set.

    Returns:
        Float tensor of shape [num_nodes] summing to 1; 0 for nodes without an edge.
    """
    source, target = edge_index
    degree = torch.bincount(source, minlength=num_nodes).float()
    is_connected = degree > 0
    num_connected = int(is_connected.sum())
    teleport = is_connected.float() / max(num_connected, 1)
    pagerank_scores = teleport.clone()
    for _ in range(PAGERANK_MAX_ITERATIONS):
        outgoing = pagerank_scores[source] / degree[source]
        received = torch.zeros(num_nodes, device=edge_index.device).index_add_(0, target, outgoing)
        new_scores = PAGERANK_DAMPING * received + (1 - PAGERANK_DAMPING) * teleport
        total_change = (new_scores - pagerank_scores).abs().sum()
        pagerank_scores = new_scores
        if total_change < num_connected * PAGERANK_TOLERANCE:
            break
    return pagerank_scores


def clip_top_scores_and_scale(scores: Tensor) -> Tensor:
    """Clip the highest scores, then divide by the maximum, as the reference code does.

    The score range is cut into NUM_SCORE_BINS equal bins. Starting from the top, bins are
    marked as outliers while they hold at most MAX_OUTLIER_FRACTION of the nodes in total, and
    every score is clipped at the lower edge of the lowest outlier bin. Without this, a few
    hubs would push every other node's scaled score towards 0.

    Args:
        scores: Float tensor of shape [num_connected_nodes], non-negative.

    Returns:
        Float tensor of shape [num_connected_nodes] in [0, 1]; 0.5 everywhere if all scores
        are equal.
    """
    lowest, highest = scores.min(), scores.max()
    if lowest == highest:
        return torch.full_like(scores, 0.5)
    bin_counts = torch.histc(scores, bins=NUM_SCORE_BINS, min=lowest.item(), max=highest.item())
    fraction_from_top = bin_counts.flip(0).cumsum(0) / scores.numel()
    num_outlier_bins = int((fraction_from_top <= MAX_OUTLIER_FRACTION).sum())
    if num_outlier_bins > 0:
        bin_width = (highest - lowest) / NUM_SCORE_BINS
        scores = scores.clamp(max=lowest + (NUM_SCORE_BINS - num_outlier_bins) * bin_width)
    return scores / scores.max()
