"""Unit tests for the activeness scores and the edge masking of MaskDGNN."""

from dataclasses import replace

import torch

from dygssl.augmentations.activeness_edge_masking import (
    ActivenessEdgeMasking,
    compute_node_activeness_scores,
    compute_node_dynamics_scores,
    compute_pagerank_scores,
    count_changed_neighbors,
    mask_low_activeness_edges,
    to_undirected_without_self_loops,
    undirected_pair_keys,
)

NUM_NODES = 40
NUM_ISOLATED_NODES = 5


def random_edge_index(seed: int, num_edges: int = 120) -> torch.Tensor:
    """Random edges among the first NUM_NODES - NUM_ISOLATED_NODES nodes (with repeats)."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, NUM_NODES - NUM_ISOLATED_NODES, (2, num_edges), generator=generator)


def neighbor_sets(edge_index: torch.Tensor) -> list[set[int]]:
    """Neighbour set of every node, ignoring self-loops and edge direction."""
    neighbors = [set() for _ in range(NUM_NODES)]
    for source, target in edge_index.t().tolist():
        if source != target:
            neighbors[source].add(target)
            neighbors[target].add(source)
    return neighbors


def test_changed_neighbors_and_dynamics_match_the_set_formulas():
    """Eq. 2-3 computed on tensors equal the per-node computation on Python sets."""
    raw_edge_index, raw_previous_edge_index = random_edge_index(0), random_edge_index(1)
    edge_index = to_undirected_without_self_loops(raw_edge_index, NUM_NODES)
    previous_edge_index = to_undirected_without_self_loops(raw_previous_edge_index, NUM_NODES)
    neighbors, previous_neighbors = (
        neighbor_sets(raw_edge_index),
        neighbor_sets(raw_previous_edge_index),
    )
    num_changed = count_changed_neighbors(edge_index, previous_edge_index, NUM_NODES)
    dynamics_scores = compute_node_dynamics_scores(edge_index, previous_edge_index, NUM_NODES)
    for node in range(NUM_NODES):
        expected_changed = len(neighbors[node] ^ previous_neighbors[node])
        previous_degree = len(previous_neighbors[node])
        if expected_changed == 0:
            expected_score = 0.0
        elif previous_degree > 0:
            expected_score = expected_changed / (previous_degree + 2.0) ** 0.5
        else:
            expected_score = expected_changed / (expected_changed - 0.5) ** 0.5
        assert num_changed[node] == expected_changed
        assert abs(dynamics_scores[node].item() - expected_score) < 1e-5


def test_pagerank_is_a_fixed_point_on_connected_nodes():
    """The scores sum to 1, are 0 on isolated nodes and satisfy the PageRank equation."""
    edge_index = to_undirected_without_self_loops(random_edge_index(0), NUM_NODES)
    neighbors = neighbor_sets(edge_index)
    pagerank_scores = compute_pagerank_scores(edge_index, NUM_NODES)
    num_connected = sum(len(node_neighbors) > 0 for node_neighbors in neighbors)
    assert abs(pagerank_scores.sum().item() - 1.0) < 1e-5
    for node in range(NUM_NODES):
        if not neighbors[node]:
            assert pagerank_scores[node] == 0
            continue
        received = sum(
            pagerank_scores[other].item() / len(neighbors[other]) for other in neighbors[node]
        )
        assert abs(pagerank_scores[node].item() - (0.15 / num_connected + 0.85 * received)) < 1e-5


def test_activeness_scores_are_in_unit_interval_and_zero_for_isolated_nodes():
    """With or without a previous snapshot, A is finite, in [0, 1], and 0 without edges."""
    for previous_edge_index in (random_edge_index(1), None):
        activeness_scores = compute_node_activeness_scores(
            random_edge_index(0), previous_edge_index, NUM_NODES
        )
        assert torch.isfinite(activeness_scores).all()
        assert activeness_scores.min() >= 0 and activeness_scores.max() <= 1
        assert (activeness_scores[-NUM_ISOLATED_NODES:] == 0).all()


def test_masking_prefers_low_activeness_edges_and_masks_both_directions(tiny_dynamic_graph):
    """About mask_ratio of the edges go, low-activeness ones first, as whole undirected edges."""
    num_nodes, mask_ratio = 400, 0.3
    generator = torch.Generator().manual_seed(0)
    one_way = torch.randint(0, num_nodes, (2, 4000), generator=generator)
    one_way = one_way[:, one_way[0] != one_way[1]]
    snapshot = replace(
        tiny_dynamic_graph.snapshots[0],
        edge_index=torch.cat([one_way, one_way.flip(0)], dim=1),
        edge_weight=None,
    )
    activeness_scores = torch.zeros(num_nodes)
    activeness_scores[: num_nodes // 2] = 1.0
    retained_snapshot = mask_low_activeness_edges(
        snapshot, activeness_scores, num_nodes, mask_ratio, generator
    )
    pair_keys = undirected_pair_keys(snapshot.edge_index, num_nodes)
    retained_keys = undirected_pair_keys(retained_snapshot.edge_index, num_nodes)
    is_masked = ~torch.isin(pair_keys, retained_keys)
    assert abs(is_masked.float().mean().item() - mask_ratio) < 0.03
    # Every direction of a retained undirected edge is still there, so no pair is half masked.
    assert retained_snapshot.edge_index.shape[1] == int((~is_masked).sum())
    is_between_active_nodes = (snapshot.edge_index < num_nodes // 2).all(dim=0)
    assert not is_masked[is_between_active_nodes].any()


def test_augmentation_masks_nothing_at_ratio_zero(tiny_dynamic_graph, seeded_generator):
    """mask_ratio = 0 returns every edge of every snapshot."""
    retained_graph = ActivenessEdgeMasking(mask_ratio=0.0)(tiny_dynamic_graph, seeded_generator)
    for snapshot, retained_snapshot in zip(
        tiny_dynamic_graph.snapshots, retained_graph.snapshots, strict=True
    ):
        assert torch.equal(snapshot.edge_index, retained_snapshot.edge_index)


def test_snapshot_with_at_most_ten_edges_is_left_unmasked(tiny_dynamic_graph, seeded_generator):
    """A snapshot with 10 stored edges keeps them all; with 11 it can lose some."""
    edge_index = torch.stack([torch.arange(11), torch.arange(1, 12)])
    activeness_scores = torch.zeros(NUM_NODES)
    for num_edges, expects_all_retained in ((10, True), (11, False)):
        snapshot = replace(
            tiny_dynamic_graph.snapshots[0], edge_index=edge_index[:, :num_edges], edge_weight=None
        )
        retained_snapshot = mask_low_activeness_edges(
            snapshot, activeness_scores, NUM_NODES, 0.9, seeded_generator
        )
        assert (retained_snapshot.edge_index.shape[1] == num_edges) == expects_all_retained
