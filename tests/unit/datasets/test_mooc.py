"""Unit tests for the MOOC dataset on a small hand-written JODIE CSV."""

import torch

from dygssl.datasets.mooc import MoocDataset

# Two students (0, 1), one course (node 2). Student 1 drops out at t = 5 (bin 1 of 3).
TINY_JODIE_CSV = """user_id,item_id,timestamp,state_label,comma_separated_list_of_features
0,0,0.0,0,1.0,0.0,0.0,0.0
1,0,1.0,0,0.0,1.0,0.0,0.0
1,0,5.0,1,0.0,0.0,1.0,0.0
0,0,9.0,0,0.0,0.0,0.0,1.0
"""


def load_tiny_mooc(tmp_path):
    """Write the tiny CSV under tmp_path/mooc/ and load it in 3 bins."""
    (tmp_path / "mooc").mkdir()
    (tmp_path / "mooc" / "mooc.csv").write_text(TINY_JODIE_CSV)
    return MoocDataset(num_bins=3).load(tmp_path)


def test_binning_activity_and_edges(tmp_path):
    """Events fall in equal-width bins; active nodes and edges follow the events."""
    graph = load_tiny_mooc(tmp_path)
    assert (graph.num_nodes, graph.num_features, len(graph.snapshots)) == (3, 6, 3)
    assert graph.snapshots[0].active_node_mask.tolist() == [True, True, True]
    assert graph.snapshots[1].active_node_mask.tolist() == [False, True, True]
    assert graph.snapshots[1].edge_index.tolist() == [[1, 2], [2, 1]]


def test_cumulative_dropout_labels(tmp_path):
    """Student 1 is labelled 1 from its dropout bin onward; the course is always -1."""
    graph = load_tiny_mooc(tmp_path)
    labels = torch.stack([snapshot.node_labels for snapshot in graph.snapshots])
    assert labels.tolist() == [[0, 0, -1], [0, 1, -1], [0, 1, -1]]


def test_node_features_count_events(tmp_path):
    """The course in bin 0 has two events: log1p(2) events, one mean event feature 0.5."""
    graph = load_tiny_mooc(tmp_path)
    course_features = graph.snapshots[0].node_features[2]
    assert torch.isclose(course_features[0], torch.log1p(torch.tensor(2.0)))
    assert torch.allclose(course_features[2:4], torch.tensor([0.5, 0.5]))
