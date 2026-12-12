"""Test reductions on intermittent nodes, directed edges and mixed edge weights."""

from dataclasses import replace

import pytest
import torch

from dygssl.input_transforms.aggregated_snapshot import AggregatedSnapshot


@pytest.fixture
def intermittent_graph(tiny_dynamic_graph):
    """Two observations of node 0, one of nodes 1 and 2, none of the others."""
    first, second = tiny_dynamic_graph.snapshots[:2]
    first = replace(
        first,
        edge_index=torch.tensor([[0, 0, 1], [0, 1, 0]]),
        edge_weight=torch.tensor([5.0, 4.0, 2.0]),
        active_node_mask=torch.tensor([True, True, False, False, False, False]),
        node_features=torch.tensor([[-2.0], [-3.0], [9.0], [9.0], [9.0], [9.0]]),
    )
    second = replace(
        second,
        edge_index=torch.tensor([[0, 0], [0, 2]]),
        edge_weight=None,
        active_node_mask=torch.tensor([True, False, True, False, False, False]),
        node_features=torch.tensor([[-4.0], [9.0], [6.0], [9.0], [9.0], [9.0]]),
    )
    return replace(tiny_dynamic_graph, snapshots=[first, second], num_features=1)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("mean_active", [-3, -3, 6]),
        ("mean", [-3, -1.5, 3]),
        ("sum", [-6, -3, 6]),
        ("max", [-2, -3, 6]),
        ("last_active", [-4, -3, 6]),
    ],
)
def test_active_features(intermittent_graph, seeded_generator, mode, expected):
    """Inactive rows are ignored, including nonzero placeholders and negative maxima."""
    transform = AggregatedSnapshot(feature_aggregation=mode)
    (snapshot,) = transform(intermittent_graph, seeded_generator).snapshots
    assert snapshot.node_features[:, 0].tolist() == expected + [0, 0, 0]
    assert snapshot.active_node_mask.tolist() == [True, True, True, False, False, False]
    assert snapshot.node_labels is None and snapshot.node_values is None


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("binary", None), ("count", [2, 1, 1, 1]), ("sum", [6, 4, 1, 2]), ("mean", [3, 4, 1, 2])],
)
def test_directed_edges(intermittent_graph, seeded_generator, mode, expected):
    """Opposite directions are distinct, and an unweighted observation contributes one."""
    transform = AggregatedSnapshot(edge_aggregation=mode)
    (snapshot,) = transform(intermittent_graph, seeded_generator).snapshots
    assert snapshot.edge_index.tolist() == [[0, 0, 0, 1], [0, 1, 2, 0]]
    if expected is None:
        assert snapshot.edge_weight is None
    else:
        assert snapshot.edge_weight.tolist() == expected


def test_edgeless_period(intermittent_graph, seeded_generator):
    """An empty edge list still has the expected two rows and aligned weights."""
    empty = replace(
        intermittent_graph.snapshots[0],
        edge_index=torch.empty(2, 0, dtype=torch.long),
        edge_weight=None,
    )
    graph = replace(intermittent_graph, snapshots=[empty])
    (snapshot,) = AggregatedSnapshot(edge_aggregation="mean")(graph, seeded_generator).snapshots
    assert snapshot.edge_index.shape == (2, 0)
    assert snapshot.edge_weight.shape == (0,)


@pytest.mark.parametrize("argument", ["feature_aggregation", "edge_aggregation"])
def test_unknown_reduction(argument):
    """Invalid modes fail at construction, before training."""
    with pytest.raises(ValueError, match=argument):
        AggregatedSnapshot(**{argument: "unknown"})
