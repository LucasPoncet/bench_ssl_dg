"""Unit tests for the DGCN backbone: new Dice similarity, aggregation, weight evolution."""

from dataclasses import replace

import torch

from dygssl.backbones.dgcn import DgcnBackbone, binary_symmetric_adjacency, new_dice_similarity
from dygssl.ssl_objectives.dgcn import shuffle_active_node_features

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
    """H^t = ReLU(D^-1/2 (A + phi S_new + I) D^-1/2 X^t W^t) (Eq. 3), with D = rowsum.

    The backbone gets each edge in one direction only, plus a self-loop on node 0: A must be
    symmetrised and the self-loop dropped (the oracle uses the tiny graph's symmetric edges).
    """
    torch.manual_seed(0)
    backbone = DgcnBackbone(
        num_features=tiny_dynamic_graph.num_features, embedding_dim=8, dice_weight=DICE_WEIGHT
    )
    num_nodes = tiny_dynamic_graph.num_nodes
    one_direction_graph = replace(
        tiny_dynamic_graph,
        snapshots=[
            replace(
                snapshot,
                edge_index=torch.cat(
                    [
                        snapshot.edge_index[:, : snapshot.edge_index.shape[1] // 2],
                        torch.tensor([[0], [0]]),
                    ],
                    dim=1,
                ),
                edge_weight=None,
            )
            for snapshot in tiny_dynamic_graph.snapshots
        ],
    )
    with torch.no_grad():
        node_embeddings = backbone(one_direction_graph)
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
            expected = torch.relu(
                normalized_adjacency @ snapshot.node_features @ gcn_weights[snapshot_index]
            )
            assert torch.allclose(node_embeddings[snapshot_index], expected, atol=1e-6)


def test_last_snapshot_gradients_reach_the_initial_weight_and_every_gate(tiny_dynamic_graph):
    """A loss on the last of 4 snapshots trains W^1 and all four gates through the unrolled LSTM.

    From the third snapshot on, the cell state is non-zero, so the forget gate gets a gradient too.
    """
    torch.manual_seed(0)
    backbone = DgcnBackbone(num_features=tiny_dynamic_graph.num_features, embedding_dim=8)
    backbone(tiny_dynamic_graph)[-1].square().sum().backward()
    for name, parameter in backbone.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


def test_weight_evolution_follows_the_matrix_lstm():
    """W^1 is the initial weight; W^2 and W^3 follow Eq. 7, the cell state being carried over."""
    torch.manual_seed(0)
    backbone = DgcnBackbone(num_features=4, embedding_dim=8)
    lstm = backbone.weight_evolution
    with torch.no_grad():
        for gate in (lstm.forget_gate, lstm.input_gate, lstm.output_gate, lstm.candidate_gate):
            gate.bias.normal_()
        gcn_weights = lstm(backbone.initial_weight, 3)

        def gate_value(gate, weight, activation):
            return activation(gate.input_matrix @ weight + gate.hidden_matrix @ weight + gate.bias)

        expected_weights, cell_state = [backbone.initial_weight], torch.zeros(4, 8)
        for _ in range(2):
            weight = expected_weights[-1]
            forget = gate_value(lstm.forget_gate, weight, torch.sigmoid)
            candidate = gate_value(lstm.candidate_gate, weight, torch.tanh)
            input_value = gate_value(lstm.input_gate, weight, torch.sigmoid)
            cell_state = forget * cell_state + input_value * candidate
            expected_weights.append(
                gate_value(lstm.output_gate, weight, torch.sigmoid) * torch.tanh(cell_state)
            )
    assert len(gcn_weights) == 3
    assert gcn_weights[0] is backbone.initial_weight
    for weight, expected_weight in zip(gcn_weights[1:], expected_weights[1:], strict=True):
        assert torch.allclose(weight, expected_weight)


def test_encoding_with_same_edges_matches_separate_forward_passes(tiny_dynamic_graph):
    """Encoding a graph and a feature-shuffled copy in one call equals two forward passes."""
    torch.manual_seed(0)
    backbone = DgcnBackbone(num_features=tiny_dynamic_graph.num_features, embedding_dim=8)
    shuffled_graph = shuffle_active_node_features(
        tiny_dynamic_graph, torch.Generator().manual_seed(0)
    )
    with torch.no_grad():
        node_embeddings, shuffled_embeddings = backbone.encode_with_same_edges(
            [tiny_dynamic_graph, shuffled_graph]
        )
        assert torch.allclose(node_embeddings, backbone(tiny_dynamic_graph))
        assert torch.allclose(shuffled_embeddings, backbone(shuffled_graph))
