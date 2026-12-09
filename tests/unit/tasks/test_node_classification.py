"""Unit tests for the node classification examples and subsets on the tiny graph."""

from dataclasses import replace

from dygssl.tasks.node_classification import build_examples


def test_training_examples_stay_inside_the_period(tiny_dynamic_graph):
    """With period [0, 1] only t = 0 has its target in the period: one example per node."""
    examples = build_examples(tiny_dynamic_graph, [0, 1])
    assert examples.snapshot_indices.tolist() == [0] * 6
    assert examples.targets.tolist() == [0, 0, 1, 1, 0, 1]
    assert examples.subset_masks["active_node"].tolist() == [True] * 5 + [False]
    assert examples.subset_masks["inactive_seen_node"].tolist() == [False] * 6
    assert examples.subset_masks["unseen_node"].tolist() == [False] * 5 + [True]
    assert not examples.subset_masks["label_switch"].any()


def test_activity_subsets_partition_all_examples(tiny_dynamic_graph):
    """Active, inactive-seen, and unseen masks form an exact partition, including paused nodes."""
    paused_node = 4
    snapshot_one_mask = tiny_dynamic_graph.snapshots[1].active_node_mask.clone()
    snapshot_one_mask[paused_node] = False
    snapshots = list(tiny_dynamic_graph.snapshots)
    snapshots[1] = replace(snapshots[1], active_node_mask=snapshot_one_mask)
    graph_with_pause = replace(tiny_dynamic_graph, snapshots=snapshots)

    examples = build_examples(graph_with_pause, [0, 1, 2, 3])
    active_node = examples.subset_masks["active_node"]
    inactive_seen_node = examples.subset_masks["inactive_seen_node"]
    unseen_node = examples.subset_masks["unseen_node"]

    counts = active_node.int() + inactive_seen_node.int() + unseen_node.int()
    assert (counts == 1).all()
    assert examples.snapshot_indices[inactive_seen_node].tolist() == [1]
    assert examples.node_indices[inactive_seen_node, 0].tolist() == [paused_node]


def test_label_switch_subset_marks_node_zero_at_t_one(tiny_dynamic_graph):
    """Node 0 goes from class 0 at t = 1 to class 1 at t = 2."""
    examples = build_examples(tiny_dynamic_graph, [0, 1, 2, 3])
    switched = examples.subset_masks["label_switch"]
    assert examples.snapshot_indices[switched].tolist() == [1]
    assert examples.node_indices[switched, 0].tolist() == [0]


def test_period_of_one_snapshot_has_no_examples(tiny_dynamic_graph):
    """A period with no (t, t + 1) pair gives an empty example set."""
    examples = build_examples(tiny_dynamic_graph, [3])
    assert examples.targets.numel() == 0
    assert examples.node_indices.shape == (0, 1)
