"""Unit tests for the MaskDGNN objective on the tiny graph."""

import torch

from dygssl.augmentations.activeness_edge_masking import undirected_pair_keys
from dygssl.backbones.mask_dgnn import MaskDgnnBackbone
from dygssl.seeding import set_global_seed
from dygssl.ssl_objectives.mask_dgnn import (
    MaskDgnnObjective,
    sample_negative_pairs,
    unique_undirected_pairs,
)


def build_backbone_and_objective(tiny_dynamic_graph):
    """A narrow backbone in eval mode (no dropout) and its objective, seeded."""
    set_global_seed(0)
    backbone = MaskDgnnBackbone(num_features=tiny_dynamic_graph.num_features, embedding_dim=8)
    return backbone.eval(), MaskDgnnObjective(embedding_dim=8, mask_ratio=0.5)


def test_same_seed_gives_the_same_loss(tiny_dynamic_graph):
    """All randomness comes from the generator: equal seeds give equal losses."""
    backbone, objective = build_backbone_and_objective(tiny_dynamic_graph)
    losses = [
        objective.compute_loss(
            backbone, tiny_dynamic_graph, torch.Generator().manual_seed(seed)
        ).loss.item()
        for seed in (3, 3, 4)
    ]
    assert losses[0] == losses[1]
    assert losses[0] != losses[2]


def test_unique_undirected_pairs_lists_each_edge_once(tiny_dynamic_graph):
    """The tiny snapshots store 4 undirected edges in both directions."""
    for snapshot in tiny_dynamic_graph.snapshots:
        edge_pairs = unique_undirected_pairs(snapshot.edge_index, tiny_dynamic_graph.num_nodes)
        assert edge_pairs.shape == (2, 4)
        assert (edge_pairs[0] < edge_pairs[1]).all()


def test_negative_pairs_are_non_edges_and_can_reach_every_node(tiny_dynamic_graph):
    """No sampled pair is an edge or a self pair; inactive nodes are drawn too."""
    num_nodes = tiny_dynamic_graph.num_nodes
    snapshot = tiny_dynamic_graph.snapshots[0]
    edge_pairs = unique_undirected_pairs(snapshot.edge_index, num_nodes).repeat(1, 50)
    negative_pairs = sample_negative_pairs(
        snapshot, edge_pairs, num_nodes, torch.Generator().manual_seed(0)
    )
    assert negative_pairs.shape[1] > 0
    assert (negative_pairs[0] != negative_pairs[1]).all()
    assert negative_pairs[1].unique().numel() == num_nodes
    assert not torch.isin(
        undirected_pair_keys(negative_pairs, num_nodes),
        undirected_pair_keys(snapshot.edge_index, num_nodes),
    ).any()
