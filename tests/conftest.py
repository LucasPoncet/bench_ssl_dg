"""Shared fixtures: a tiny but real dynamic graph, its temporal split and a seeded generator."""

import pytest
import torch

from dygssl.dynamic_graph import DynamicGraph, GraphSnapshot
from dygssl.temporal_split import TemporalSplit

TINY_NUM_SNAPSHOTS = 4
TINY_NUM_NODES = 6
TINY_NUM_FEATURES = 4
TINY_NUM_CLASSES = 2
INACTIVE_NODE_AT_FIRST_SNAPSHOT = 5
LABEL_SWITCH_NODE = 0
GENERATOR_SEED = 0

# Node 0 switches from class 0 to class 1 at t = 2; node 5 does not exist at t = 0.
TINY_NODE_LABELS = [
    [0, 0, 1, 1, 0, -1],
    [0, 0, 1, 1, 0, 1],
    [1, 0, 1, 1, 0, 1],
    [1, 0, 1, 1, 0, 1],
]
TINY_EDGES = [
    [(0, 1), (1, 2), (2, 3), (3, 4)],
    [(0, 1), (1, 2), (2, 3), (4, 5)],
    [(0, 2), (1, 2), (3, 4), (4, 5)],
    [(0, 2), (2, 3), (3, 5), (4, 5)],
]


def build_tiny_snapshot(snapshot_index: int) -> GraphSnapshot:
    """Build snapshot `snapshot_index` of the tiny graph (undirected edges stored both ways)."""
    edge_pairs = TINY_EDGES[snapshot_index]
    sources = [source for source, target in edge_pairs] + [target for source, target in edge_pairs]
    targets = [target for source, target in edge_pairs] + [source for source, target in edge_pairs]
    active_node_mask = torch.ones(TINY_NUM_NODES, dtype=torch.bool)
    if snapshot_index == 0:
        active_node_mask[INACTIVE_NODE_AT_FIRST_SNAPSHOT] = False
    feature_generator = torch.Generator().manual_seed(100 + snapshot_index)
    return GraphSnapshot(
        edge_index=torch.tensor([sources, targets], dtype=torch.long),
        edge_weight=torch.ones(len(sources)),
        node_features=torch.randn(TINY_NUM_NODES, TINY_NUM_FEATURES, generator=feature_generator),
        active_node_mask=active_node_mask,
        node_labels=torch.tensor(TINY_NODE_LABELS[snapshot_index], dtype=torch.long),
        node_values=torch.rand(TINY_NUM_NODES, 1, generator=feature_generator),
    )


@pytest.fixture
def tiny_dynamic_graph() -> DynamicGraph:
    """4 snapshots, 6 nodes, 4 features, 2 classes, one inactive node and one label switch."""
    return DynamicGraph(
        name="tiny",
        snapshots=[build_tiny_snapshot(index) for index in range(TINY_NUM_SNAPSHOTS)],
        num_nodes=TINY_NUM_NODES,
        num_features=TINY_NUM_FEATURES,
        num_classes=TINY_NUM_CLASSES,
    )


@pytest.fixture
def tiny_temporal_split() -> TemporalSplit:
    """Snapshots 0-1 for training, 2 for validation, 3 for testing."""
    return TemporalSplit(
        train_snapshot_indices=[0, 1], val_snapshot_indices=[2], test_snapshot_indices=[3]
    )


@pytest.fixture
def seeded_generator() -> torch.Generator:
    """A CPU torch.Generator seeded with GENERATOR_SEED."""
    return torch.Generator().manual_seed(GENERATOR_SEED)
