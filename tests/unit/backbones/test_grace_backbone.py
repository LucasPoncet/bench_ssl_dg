"""Compare the GRACE encoder with the paper's dense two-layer GCN (Eqs. 7-8)."""

import pytest
import torch
from torch.nn import functional

from dygssl.backbones.grace import GraceBackbone


@pytest.mark.parametrize("activation", ["relu", "prelu"])
def test_grace_encoder(tiny_dynamic_graph, activation):
    """Use the same activation at both layers, including the output, without temporal state."""
    graph = tiny_dynamic_graph
    backbone = GraceBackbone(graph.num_features, embedding_dim=8, activation=activation)
    assert backbone.first_layer.out_channels == 16
    assert sum(isinstance(layer, torch.nn.PReLU) for layer in backbone.modules()) == (
        activation == "prelu"
    )
    output = backbone(graph)
    for index, snapshot in enumerate(graph.snapshots):
        adjacency = torch.eye(graph.num_nodes)
        adjacency[snapshot.edge_index[1], snapshot.edge_index[0]] = snapshot.edge_weight
        inverse_degree = adjacency.sum(dim=1).rsqrt()
        normalized = inverse_degree[:, None] * adjacency * inverse_degree[None, :]
        features = snapshot.node_features
        for layer in (backbone.first_layer, backbone.second_layer):
            features = normalized @ features @ layer.lin.weight.T + layer.bias
            if activation == "prelu":
                features = functional.prelu(features, backbone.activation.weight)
            else:
                features = functional.relu(features)
        torch.testing.assert_close(output[index], features)


def test_unknown_activation():
    """Only the two activations from the reference configs are available."""
    with pytest.raises(ValueError, match="activation"):
        GraceBackbone(4, activation="gelu")
