"""Assertions on DynamicGraph values, shared by the input-transform and augmentation contracts."""

import torch

from dygssl.dynamic_graph import DynamicGraph, GraphSnapshot


def assert_graphs_equal(expected: DynamicGraph, actual: DynamicGraph) -> None:
    """Assert that two dynamic graphs hold the same metadata and the same tensors.

    Args:
        expected: Reference graph.
        actual: Graph to compare.

    Raises:
        AssertionError: If any field differs.
    """
    assert (expected.name, expected.num_nodes) == (actual.name, actual.num_nodes)
    assert (expected.num_features, expected.num_classes) == (
        actual.num_features,
        actual.num_classes,
    )
    assert len(expected.snapshots) == len(actual.snapshots)
    for expected_snapshot, actual_snapshot in zip(
        expected.snapshots, actual.snapshots, strict=True
    ):
        _assert_snapshots_equal(expected_snapshot, actual_snapshot)


def _assert_snapshots_equal(expected: GraphSnapshot, actual: GraphSnapshot) -> None:
    """Assert that two snapshots hold the same tensors (None fields must match)."""
    for field_name in (
        "edge_index",
        "edge_weight",
        "node_features",
        "active_node_mask",
        "node_labels",
        "node_values",
    ):
        expected_value = getattr(expected, field_name)
        actual_value = getattr(actual, field_name)
        if expected_value is None or actual_value is None:
            assert expected_value is None and actual_value is None, field_name
            continue
        assert torch.equal(expected_value, actual_value), field_name
