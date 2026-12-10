"""Unit tests for the CLDG++ backbone on the tiny graph."""

import torch

from dygssl.backbones.cldg_plus_plus import CldgPlusPlusBackbone
from dygssl.backbones.per_snapshot_gcn import PerSnapshotGCN
from dygssl.seeding import set_global_seed


def build_backbone(tiny_dynamic_graph) -> CldgPlusPlusBackbone:
    """A narrow, seeded CLDG++ backbone."""
    set_global_seed(0)
    return CldgPlusPlusBackbone(
        num_features=tiny_dynamic_graph.num_features, hidden_dim=8, embedding_dim=8
    )


def test_forward_is_a_per_snapshot_gcn_with_the_local_weights(tiny_dynamic_graph):
    """A `per_snapshot_gcn` loaded with the local encoder's weights gives the same embeddings."""
    backbone = build_backbone(tiny_dynamic_graph)
    per_snapshot_gcn = PerSnapshotGCN(
        tiny_dynamic_graph.num_features, hidden_dim=8, embedding_dim=8
    )
    per_snapshot_gcn.load_state_dict(backbone.local_encoder.state_dict())
    with torch.no_grad():
        assert torch.equal(backbone(tiny_dynamic_graph), per_snapshot_gcn(tiny_dynamic_graph))


def test_global_encoder_has_its_own_weights(tiny_dynamic_graph):
    """The two encoders share no parameter and give different embeddings of the same graph."""
    backbone = build_backbone(tiny_dynamic_graph)
    local_parameters = {id(parameter) for parameter in backbone.local_encoder.parameters()}
    assert all(
        id(parameter) not in local_parameters for parameter in backbone.global_encoder.parameters()
    )
    with torch.no_grad():
        global_embeddings = backbone.encode_global(tiny_dynamic_graph)
        assert global_embeddings.shape == backbone(tiny_dynamic_graph).shape
        assert not torch.allclose(global_embeddings, backbone(tiny_dynamic_graph))
