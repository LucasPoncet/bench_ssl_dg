"""Unit tests for the STDGL objective's losses on the tiny graph, against dense computations."""

from dataclasses import replace

import torch

from dygssl.ssl_objectives.stdgl import (
    StdglObjective,
    adjacency_reconstruction_distance,
    row_discrepancy,
    temporal_disentangling_loss,
)

EMBEDDING_DIM = 5


def random_embeddings(num_nodes: int, seed: int) -> torch.Tensor:
    """Float tensor of shape [num_nodes, EMBEDDING_DIM] drawn from a seeded generator."""
    return torch.randn(num_nodes, EMBEDDING_DIM, generator=torch.Generator().manual_seed(seed))


def test_reconstruction_distance_matches_dense(tiny_dynamic_graph):
    """Equals mean((H H^T - A)^2) over active nodes, with duplicate edges adding up."""
    snapshot = tiny_dynamic_graph.snapshots[0]
    snapshot = replace(
        snapshot,
        edge_index=torch.cat([snapshot.edge_index, snapshot.edge_index[:, :1]], dim=1),
        edge_weight=torch.cat([snapshot.edge_weight, snapshot.edge_weight[:1]]),
    )
    embeddings = random_embeddings(tiny_dynamic_graph.num_nodes, seed=0)
    adjacency = torch.zeros(tiny_dynamic_graph.num_nodes, tiny_dynamic_graph.num_nodes)
    adjacency.index_put_(tuple(snapshot.edge_index), snapshot.edge_weight, accumulate=True)
    active = snapshot.active_node_mask
    expected = (
        (embeddings[active] @ embeddings[active].T - adjacency[active][:, active]).pow(2).mean()
    )
    assert torch.allclose(adjacency_reconstruction_distance(embeddings, snapshot), expected)


def test_row_discrepancy_matches_dense():
    """Equals the unbiased MMD^2 of Eq. 4 computed on explicit adjacency rows."""
    num_nodes = 6
    first, second = random_embeddings(num_nodes, seed=1), random_embeddings(num_nodes, seed=2)
    is_column = torch.tensor([True, True, True, False, True, True])
    row_nodes = torch.tensor([0, 2, 4, 5])
    first_rows = (first @ first.T)[row_nodes][:, is_column]
    second_rows = (second @ second.T)[row_nodes][:, is_column]
    off_diagonal = ~torch.eye(len(row_nodes), dtype=torch.bool)
    first_distances = torch.cdist(first_rows, first_rows).pow(2)[off_diagonal]
    second_distances = torch.cdist(second_rows, second_rows).pow(2)[off_diagonal]
    cross_distances = torch.cdist(first_rows, second_rows).pow(2).flatten()
    bandwidth = torch.cat([first_distances, second_distances, cross_distances]).mean()
    expected = (
        torch.exp(-first_distances / bandwidth).mean()
        - 2 * torch.exp(-cross_distances / bandwidth).mean()
        + torch.exp(-second_distances / bandwidth).mean()
    )
    actual = row_discrepancy(first, second, is_column, row_nodes)
    assert torch.allclose(actual, expected, atol=1e-5)


def test_temporal_disentangling_loss_by_hand():
    """Constant consistency, shift moved by 0.5 per dimension: loss = max(0, 0 - 0.5 + beta)."""
    consistency = torch.zeros(2, 3, 2)
    shift = torch.zeros(2, 3, 2)
    shift[1] += 0.5
    shift[1, 2] += 100.0  # node 2 is inactive at t = 0, so it is ignored
    is_active = torch.tensor([[True, True, False], [True, True, True]])
    assert torch.isclose(
        temporal_disentangling_loss(shift, consistency, is_active, tolerance=1.0),
        torch.tensor(0.5),
    )
    assert temporal_disentangling_loss(shift, consistency, is_active, tolerance=0.2) == 0


def test_same_seed_gives_same_loss(tiny_dynamic_graph, small_stdgl_backbone):
    """Two loss computations with the same generator seed are identical."""
    objective = StdglObjective(embedding_dim=small_stdgl_backbone.embedding_dim)
    with torch.no_grad():
        first = objective.compute_loss(
            small_stdgl_backbone, tiny_dynamic_graph, torch.Generator().manual_seed(3)
        )
        second = objective.compute_loss(
            small_stdgl_backbone, tiny_dynamic_graph, torch.Generator().manual_seed(3)
        )
    assert torch.equal(first.loss, second.loss)
    assert set(first.logged_values) == {
        "loss_temporal_disentangling",
        "loss_reconstruction",
        "loss_discrepancy",
    }
