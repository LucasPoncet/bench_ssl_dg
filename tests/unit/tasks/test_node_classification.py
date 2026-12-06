"""Unit tests for the node classification examples and subsets on the tiny graph."""

from dygssl.tasks.node_classification import build_examples


def test_training_examples_stay_inside_the_period(tiny_dynamic_graph):
    """With period [0, 1] only t = 0 has its target in the period: one example per node."""
    examples = build_examples(tiny_dynamic_graph, [0, 1])
    assert examples.snapshot_indices.tolist() == [0] * 6
    assert examples.targets.tolist() == [0, 0, 1, 1, 0, 1]
    assert examples.subset_masks["unseen_node"].tolist() == [False] * 5 + [True]
    assert not examples.subset_masks["label_switch"].any()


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
