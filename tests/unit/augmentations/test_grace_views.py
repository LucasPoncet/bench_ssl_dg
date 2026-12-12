"""Unit tests for the two stochastic GRACE corruptions."""

from dataclasses import replace

import pytest
import torch

from dygssl.augmentations.edge_dropping import EdgeDropping
from dygssl.augmentations.feature_masking import FeatureMasking


def test_edge_dropping_preserves_weight_alignment(tiny_dynamic_graph, seeded_generator):
    """Draw once per stored direction, not once per undirected pair."""
    snapshot = tiny_dynamic_graph.snapshots[0]
    weights = torch.arange(snapshot.edge_index.shape[1], dtype=torch.float)
    graph = replace(tiny_dynamic_graph, snapshots=[replace(snapshot, edge_weight=weights)])
    keep = torch.rand(len(weights), generator=seeded_generator.clone_state()) >= 0.5
    (view,) = EdgeDropping(0.5)(graph, seeded_generator).snapshots
    torch.testing.assert_close(view.edge_index, snapshot.edge_index[:, keep])
    torch.testing.assert_close(view.edge_weight, weights[keep])
    torch.testing.assert_close(view.active_node_mask, snapshot.active_node_mask)


def test_feature_mask_is_shared_across_nodes(tiny_dynamic_graph, seeded_generator):
    """A dropped column is zero for every node; surviving features are not rescaled."""
    graph = tiny_dynamic_graph.up_to(0)
    draws = torch.rand(graph.num_features, generator=seeded_generator.clone_state())
    (view,) = FeatureMasking(0.5)(graph, seeded_generator).snapshots
    expected = graph.snapshots[0].node_features.clone()
    expected[:, draws < 0.5] = 0
    torch.testing.assert_close(view.node_features, expected)


@pytest.mark.parametrize("augmentation", [EdgeDropping, FeatureMasking])
@pytest.mark.parametrize("rate", [-0.1, 1.1])
def test_invalid_probability(augmentation, rate):
    """Reject invalid corruption rates."""
    with pytest.raises(ValueError, match="must be in"):
        augmentation(rate)
