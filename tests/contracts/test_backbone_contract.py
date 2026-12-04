"""Contract test run on every registered backbone (DynamicGraphBackbone).

Construction rule: built with `cls(num_features=graph.num_features)`; other constructor
parameters have defaults.
"""

from dataclasses import replace

import pytest
import torch
from registry_parametrization import registered_names

import dygssl.backbones  # noqa: F401  (importing the package registers the backbones)
from dygssl.registry import BACKBONE_REGISTRY
from dygssl.seeding import set_global_seed

LAST_UNCHANGED_SNAPSHOT = 1


def build_backbone(backbone_name: str, num_features: int) -> torch.nn.Module:
    """Build a backbone in eval mode, with seeded weight initialisation."""
    set_global_seed(0)
    return BACKBONE_REGISTRY.get(backbone_name)(num_features=num_features).eval()


@pytest.mark.parametrize("backbone_name", registered_names(BACKBONE_REGISTRY))
def test_backbone_output_shape_and_finite(backbone_name: str, tiny_dynamic_graph):
    """Output is float [num_snapshots, num_nodes, embedding_dim] with finite values."""
    backbone = build_backbone(backbone_name, tiny_dynamic_graph.num_features)
    node_embeddings = backbone(tiny_dynamic_graph)
    expected_shape = (
        len(tiny_dynamic_graph.snapshots),
        tiny_dynamic_graph.num_nodes,
        backbone.embedding_dim,
    )
    assert tuple(node_embeddings.shape) == expected_shape
    assert node_embeddings.is_floating_point()
    assert torch.isfinite(node_embeddings).all()


@pytest.mark.parametrize("backbone_name", registered_names(BACKBONE_REGISTRY))
def test_backbone_is_causal(backbone_name: str, tiny_dynamic_graph):
    """Changing the snapshots after t leaves the embedding rows <= t unchanged."""
    backbone = build_backbone(backbone_name, tiny_dynamic_graph.num_features)
    changed_snapshots = list(tiny_dynamic_graph.snapshots)
    for snapshot_index in range(LAST_UNCHANGED_SNAPSHOT + 1, len(changed_snapshots)):
        snapshot = changed_snapshots[snapshot_index]
        changed_snapshots[snapshot_index] = replace(
            snapshot,
            node_features=snapshot.node_features + 10.0,
            edge_index=snapshot.edge_index.flip(1)[:, :2],
            edge_weight=None,
        )
    changed_graph = replace(tiny_dynamic_graph, snapshots=changed_snapshots)
    with torch.no_grad():
        original_embeddings = backbone(tiny_dynamic_graph)
        changed_embeddings = backbone(changed_graph)
    rows_to_compare = slice(0, LAST_UNCHANGED_SNAPSHOT + 1)
    assert torch.allclose(original_embeddings[rows_to_compare], changed_embeddings[rows_to_compare])
