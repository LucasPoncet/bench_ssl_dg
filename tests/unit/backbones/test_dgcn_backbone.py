"""Unit tests for the DGCN backbone: new Dice similarity, aggregation, weight evolution."""

import torch

from dygssl.backbones.dgcn import DgcnBackbone, binary_symmetric_adjacency, new_dice_similarity

DICE_WEIGHT = 0.6


def test_new_dice_similarity_counts_each_node_as_its_own_neighbour():
    """Path 0 - 1 - 2 and isolated node 3, each edge given in one direction only (Eq. 2)."""
    adjacency = binary_symmetric_adjacency(torch.tensor([[0, 1], [1, 2]]), num_nodes=4)
    similarity = new_dice_similarity(adjacency).to_dense()
    expected = torch.tensor(
        [
            [1.0, 0.8, 0.5, 0.0],
            [0.8, 1.0, 0.8, 0.0],
            [0.5, 0.8, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    assert torch.allclose(similarity, expected)


def test_backbone_matches_the_dense_formula(tiny_dynamic_graph):
    """In eval mode, H^t = PReLU(D^-1/2 (A + phi S_new + I) D^-1/2 X^t W^t + b) (Eq. 3)."""
    torch.manual_seed(0)
    backbone = DgcnBackbone(
        num_features=tiny_dynamic_graph.num_features, embedding_dim=8, dice_weight=DICE_WEIGHT
    ).eval()
    num_nodes = tiny_dynamic_graph.num_nodes
    with torch.no_grad():
        node_embeddings = backbone(tiny_dynamic_graph)
        gcn_weights = backbone.weight_evolution(
            backbone.initial_weight, len(tiny_dynamic_graph.snapshots)
        )
        for snapshot_index, snapshot in enumerate(tiny_dynamic_graph.snapshots):
            adjacency = torch.zeros(num_nodes, num_nodes)
            adjacency[snapshot.edge_index[0], snapshot.edge_index[1]] = 1.0
            closed_adjacency = adjacency + torch.eye(num_nodes)
            neighbourhood_sizes = closed_adjacency.sum(dim=1)
            dice_similarity = (
                2
                * (closed_adjacency @ closed_adjacency)
                / (neighbourhood_sizes[:, None] + neighbourhood_sizes[None, :])
            )
            weighted_adjacency = adjacency + DICE_WEIGHT * dice_similarity + torch.eye(num_nodes)
            inverse_sqrt_degrees = weighted_adjacency.sum(dim=1).rsqrt()
            normalized_adjacency = (
                inverse_sqrt_degrees[:, None] * weighted_adjacency * inverse_sqrt_degrees[None, :]
            )
            expected = backbone.activation(
                normalized_adjacency @ snapshot.node_features @ gcn_weights[snapshot_index]
                + backbone.bias
            )
            assert torch.allclose(node_embeddings[snapshot_index], expected, atol=1e-6)


def test_weight_evolution_follows_the_matrix_lstm():
    """W^1 is the initial weight and W^2 = O * tanh(I * C_tilde), the cell state starting at 0."""
    torch.manual_seed(0)
    backbone = DgcnBackbone(num_features=4, embedding_dim=8)
    lstm = backbone.weight_evolution
    with torch.no_grad():
        gcn_weights = lstm(backbone.initial_weight, 3)
        first_weight = backbone.initial_weight
        expected_second_weight = lstm.output_gate(first_weight) * torch.tanh(
            lstm.input_gate(first_weight) * lstm.candidate_gate(first_weight)
        )
    assert len(gcn_weights) == 3
    assert gcn_weights[0] is backbone.initial_weight
    assert torch.allclose(gcn_weights[1], expected_second_weight)
    assert not torch.allclose(gcn_weights[2], gcn_weights[1])
