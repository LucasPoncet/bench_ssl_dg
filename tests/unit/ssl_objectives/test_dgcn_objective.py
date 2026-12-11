"""Unit tests for the DGCN objective on the tiny graph."""

import torch

from dygssl.backbones.dgcn import DgcnBackbone
from dygssl.seeding import set_global_seed
from dygssl.ssl_objectives.dgcn import DgcnObjective, shuffle_active_node_features


def test_same_seed_gives_the_same_loss(tiny_dynamic_graph):
    """All randomness comes from the generator: equal seeds give equal losses."""
    set_global_seed(0)
    backbone = DgcnBackbone(num_features=tiny_dynamic_graph.num_features, embedding_dim=8).eval()
    objective = DgcnObjective(embedding_dim=8)
    losses = [
        objective.compute_loss(
            backbone, tiny_dynamic_graph, torch.Generator().manual_seed(seed)
        ).loss.item()
        for seed in (3, 3, 4)
    ]
    assert losses[0] == losses[1]
    assert losses[0] != losses[2]


def test_shuffle_permutes_the_features_of_active_nodes_only(tiny_dynamic_graph):
    """Inactive node 5 keeps its features at t = 0; active rows are permuted; input unchanged."""
    snapshots = tiny_dynamic_graph.snapshots
    original_features = [snapshot.node_features.clone() for snapshot in snapshots]
    shuffled_graph = shuffle_active_node_features(
        tiny_dynamic_graph, torch.Generator().manual_seed(0)
    )
    for snapshot, shuffled_snapshot, features in zip(
        snapshots, shuffled_graph.snapshots, original_features, strict=True
    ):
        assert torch.equal(snapshot.node_features, features)
        assert torch.equal(shuffled_snapshot.edge_index, snapshot.edge_index)
        is_active = snapshot.active_node_mask
        assert torch.equal(
            shuffled_snapshot.node_features[~is_active], snapshot.node_features[~is_active]
        )
        assert torch.equal(
            shuffled_snapshot.node_features[is_active].sort(dim=0).values,
            snapshot.node_features[is_active].sort(dim=0).values,
        )
    assert not torch.equal(
        shuffled_graph.snapshots[0].node_features, tiny_dynamic_graph.snapshots[0].node_features
    )
