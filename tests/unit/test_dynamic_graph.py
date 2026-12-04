"""Unit tests for GraphSnapshot and DynamicGraph (validation, up_to, to)."""

from dataclasses import replace

import pytest
import torch

from dygssl.dynamic_graph import DynamicGraph


def test_tiny_graph_is_valid(tiny_dynamic_graph):
    """The conftest fixture passes validation and has the documented properties."""
    assert len(tiny_dynamic_graph.snapshots) == 4
    assert not tiny_dynamic_graph.snapshots[0].active_node_mask[5]
    first_labels = tiny_dynamic_graph.snapshots[0].node_labels
    last_labels = tiny_dynamic_graph.snapshots[3].node_labels
    assert first_labels[0] != last_labels[0]


def test_empty_snapshot_list_is_rejected():
    """A graph without snapshots raises ValueError."""
    with pytest.raises(ValueError, match="no snapshots"):
        DynamicGraph(name="empty", snapshots=[], num_nodes=1, num_features=1, num_classes=0)


@pytest.mark.parametrize(
    ("field_name", "bad_value", "message"),
    [
        ("edge_index", torch.zeros(2, 3), "dtype"),
        ("edge_index", torch.tensor([[0], [9]]), "outside"),
        ("node_features", torch.zeros(6, 5), "shape"),
        ("node_features", torch.zeros(6, 4, dtype=torch.long), "floating-point"),
        ("active_node_mask", torch.ones(6), "dtype"),
        ("node_labels", torch.zeros(5, dtype=torch.long), "shape"),
        ("node_values", torch.zeros(5, 1), "rows"),
        ("edge_weight", torch.ones(1), "shape"),
    ],
)
def test_invalid_snapshot_is_rejected(tiny_dynamic_graph, field_name, bad_value, message):
    """A snapshot with a wrong shape or dtype raises ValueError naming the problem."""
    bad_snapshot = replace(tiny_dynamic_graph.snapshots[1], **{field_name: bad_value})
    snapshots = [tiny_dynamic_graph.snapshots[0], bad_snapshot]
    with pytest.raises(ValueError, match=message):
        replace(tiny_dynamic_graph, snapshots=snapshots)


def test_up_to_keeps_prefix(tiny_dynamic_graph):
    """up_to(t) keeps snapshots 0 to t included and leaves the original unchanged."""
    prefix_graph = tiny_dynamic_graph.up_to(1)
    assert prefix_graph.snapshots == tiny_dynamic_graph.snapshots[:2]
    assert len(tiny_dynamic_graph.snapshots) == 4


@pytest.mark.parametrize("last_snapshot_index", [-1, 4])
def test_up_to_rejects_out_of_range_index(tiny_dynamic_graph, last_snapshot_index):
    """up_to raises ValueError outside [0, num_snapshots - 1]."""
    with pytest.raises(ValueError):
        tiny_dynamic_graph.up_to(last_snapshot_index)


def test_to_device_copies_tensors(tiny_dynamic_graph):
    """to(device) returns an equal graph on the target device."""
    moved_graph = tiny_dynamic_graph.to(torch.device("cpu"))
    assert moved_graph is not tiny_dynamic_graph
    assert torch.equal(
        moved_graph.snapshots[2].node_features, tiny_dynamic_graph.snapshots[2].node_features
    )
