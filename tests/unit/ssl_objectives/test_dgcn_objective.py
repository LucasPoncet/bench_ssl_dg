"""Unit tests for the DGCN objective on the tiny graph."""

from dataclasses import replace

import torch
from torch.nn import functional

from dygssl.backbones.dgcn import DgcnBackbone
from dygssl.seeding import set_global_seed
from dygssl.ssl_objectives.dgcn import DgcnObjective, shuffle_active_node_features

EMBEDDING_DIM = 8
INACTIVE_NODE = 5  # inactive at t = 0 in the tiny graph


def build_backbone_and_objective(tiny_dynamic_graph):
    """A narrow DGCN backbone and its objective, seeded."""
    set_global_seed(0)
    backbone = DgcnBackbone(
        num_features=tiny_dynamic_graph.num_features, embedding_dim=EMBEDDING_DIM
    )
    return backbone, DgcnObjective(embedding_dim=EMBEDDING_DIM)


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


def test_loss_is_the_mean_dgi_cross_entropy_over_active_nodes(tiny_dynamic_graph):
    """L^t = BCE of h^T B sigmoid(mean of active h) (Eq. 4-6), averaged over the snapshots."""
    backbone, objective = build_backbone_and_objective(tiny_dynamic_graph)
    loss_output = objective.compute_loss(
        backbone, tiny_dynamic_graph, torch.Generator().manual_seed(0)
    )
    shuffled_graph = shuffle_active_node_features(
        tiny_dynamic_graph, torch.Generator().manual_seed(0)
    )
    node_embeddings, shuffled_embeddings = backbone(tiny_dynamic_graph), backbone(shuffled_graph)
    expected_losses = []
    for snapshot_index, snapshot in enumerate(tiny_dynamic_graph.snapshots):
        is_active = snapshot.active_node_mask
        true_embeddings = node_embeddings[snapshot_index][is_active]
        readout = torch.sigmoid(true_embeddings.mean(dim=0))
        scores = objective.discriminator.weight @ readout
        active_shuffled_embeddings = shuffled_embeddings[snapshot_index][is_active]
        logits = torch.cat([true_embeddings, active_shuffled_embeddings]) @ scores
        num_active_nodes = int(is_active.sum())
        labels = torch.cat([torch.ones(num_active_nodes), torch.zeros(num_active_nodes)])
        expected_losses.append(functional.binary_cross_entropy_with_logits(logits, labels))
    assert torch.allclose(loss_output.loss, torch.stack(expected_losses).mean())
    loss_output.loss.backward()
    assert objective.discriminator.weight.grad.abs().sum() > 0
    assert backbone.initial_weight.grad.abs().sum() > 0


def test_inactive_node_features_do_not_change_the_loss(tiny_dynamic_graph):
    """Changing the features of node 5, inactive and isolated at t = 0, leaves the loss as is."""
    backbone, objective = build_backbone_and_objective(tiny_dynamic_graph)
    first_snapshot = tiny_dynamic_graph.snapshots[0]
    changed_features = first_snapshot.node_features.clone()
    changed_features[INACTIVE_NODE] += 100.0
    changed_graph = replace(
        tiny_dynamic_graph,
        snapshots=[
            replace(first_snapshot, node_features=changed_features),
            *tiny_dynamic_graph.snapshots[1:],
        ],
    )
    losses = [
        objective.compute_loss(backbone, graph, torch.Generator().manual_seed(0)).loss
        for graph in (tiny_dynamic_graph, changed_graph)
    ]
    assert torch.allclose(losses[0], losses[1])


def test_shuffle_permutes_the_feature_rows_of_active_nodes_only(tiny_dynamic_graph):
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
        assert sorted(map(tuple, shuffled_snapshot.node_features[is_active].tolist())) == sorted(
            map(tuple, snapshot.node_features[is_active].tolist())
        )
    assert not torch.equal(
        shuffled_graph.snapshots[0].node_features, tiny_dynamic_graph.snapshots[0].node_features
    )
