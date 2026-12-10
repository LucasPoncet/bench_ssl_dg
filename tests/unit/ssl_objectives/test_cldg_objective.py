"""Unit tests for the CLDG objective on the tiny graph."""

import math

import pytest
import torch

from dygssl.backbones.per_snapshot_gcn import PerSnapshotGCN
from dygssl.seeding import set_global_seed
from dygssl.ssl_objectives.cldg import (
    CldgObjective,
    CldgProjectionHead,
    build_timespan_view,
    sample_timespan_views,
    symmetric_info_nce_loss,
    timespan_snapshot_range,
)


def build_backbone(tiny_dynamic_graph) -> PerSnapshotGCN:
    """A narrow, seeded per-snapshot GCN."""
    set_global_seed(0)
    return PerSnapshotGCN(
        num_features=tiny_dynamic_graph.num_features, hidden_dim=8, embedding_dim=8
    )


def test_same_seed_gives_the_same_loss(tiny_dynamic_graph):
    """All randomness comes from the generator: equal seeds give equal losses."""
    backbone = build_backbone(tiny_dynamic_graph)
    objective = CldgObjective(embedding_dim=8)
    losses = [
        objective.compute_loss(
            backbone, tiny_dynamic_graph, torch.Generator().manual_seed(seed)
        ).loss.item()
        for seed in (1, 1, 2)
    ]
    assert losses[0] == losses[1]
    assert losses[0] != losses[2]


def test_only_nodes_active_in_every_view_are_contrasted(tiny_dynamic_graph, seeded_generator):
    """The four views are the four snapshots; node 5 is inactive in the first."""
    objective = CldgObjective(embedding_dim=8, num_views=4)
    loss_output = objective.compute_loss(
        build_backbone(tiny_dynamic_graph), tiny_dynamic_graph, seeded_generator
    )
    assert loss_output.logged_values["num_contrasted_nodes"] == tiny_dynamic_graph.num_nodes - 1


def test_node_batch_size_caps_the_contrasted_nodes(tiny_dynamic_graph, seeded_generator):
    """At most `node_batch_size` shared nodes enter the loss."""
    objective = CldgObjective(embedding_dim=8, node_batch_size=3)
    loss_output = objective.compute_loss(
        build_backbone(tiny_dynamic_graph), tiny_dynamic_graph, seeded_generator
    )
    assert loss_output.logged_values["num_contrasted_nodes"] == 3


@pytest.mark.parametrize(("num_timespans", "num_views"), [(4, 5), (4, 1), (1, 2)])
def test_views_that_do_not_fit_are_refused(num_timespans, num_views):
    """More views than timespans, or a single view, raise at construction."""
    with pytest.raises(ValueError, match="num_views"):
        CldgObjective(8, num_timespans, num_views)


def test_views_are_distinct_timespans(tiny_dynamic_graph):
    """With s = v = 4 on 4 snapshots, the views are the 4 snapshots, in a drawn order."""
    for seed in range(5):
        views = sample_timespan_views(tiny_dynamic_graph, 4, 4, torch.Generator().manual_seed(seed))
        view_features = [view.snapshots[0].node_features for view in views]
        for snapshot in tiny_dynamic_graph.snapshots:
            assert (
                sum(torch.equal(snapshot.node_features, features) for features in view_features)
                == 1
            )


def test_timespans_partition_the_snapshots():
    """When s divides the number of snapshots, the s timespans are disjoint and cover them."""
    ranges = [timespan_snapshot_range(timespan_index, 4, 20) for timespan_index in range(4)]
    assert ranges == [(0, 5), (5, 10), (10, 15), (15, 20)]
    assert [timespan_snapshot_range(timespan_index, 3, 21) for timespan_index in range(3)] == [
        (0, 7),
        (7, 14),
        (14, 21),
    ]


def test_timespan_covers_every_snapshot_it_intersects():
    """A fractional timespan is rounded outwards and never empty."""
    ranges = [timespan_snapshot_range(timespan_index, 4, 6) for timespan_index in range(4)]
    assert ranges == [(0, 2), (1, 3), (3, 5), (4, 6)]
    ranges = [timespan_snapshot_range(timespan_index, 4, 2) for timespan_index in range(4)]
    assert ranges == [(0, 1), (0, 1), (1, 2), (1, 2)]


def test_timespan_view_merges_edges_features_and_active_nodes(tiny_dynamic_graph):
    """Snapshots 0 and 1 share 3 of their 4 edges; node 5 is active only in the second."""
    view = build_timespan_view(tiny_dynamic_graph, 0, 2)
    assert len(view.snapshots) == 1
    view_snapshot = view.snapshots[0]
    undirected_edges = {tuple(sorted(edge)) for edge in view_snapshot.edge_index.T.tolist()}
    assert undirected_edges == {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)}
    assert view_snapshot.edge_index.shape[1] == 10
    assert torch.equal(view_snapshot.edge_weight, torch.ones(10))
    first_snapshot, second_snapshot = tiny_dynamic_graph.snapshots[:2]
    assert torch.allclose(
        view_snapshot.node_features,
        (first_snapshot.node_features + second_snapshot.node_features) / 2,
    )
    assert view_snapshot.active_node_mask.all()
    assert view_snapshot.node_labels is None


def test_info_nce_of_perfectly_aligned_views():
    """With one-hot embeddings, the loss is log(exp(1 / tau) + N - 1) - 1 / tau."""
    embeddings = torch.eye(5)
    loss = symmetric_info_nce_loss(embeddings, embeddings, temperature=0.5)
    assert loss.item() == pytest.approx(math.log(math.exp(2.0) + 4) - 2.0)


def test_info_nce_is_lower_for_aligned_than_for_permuted_views():
    """Pairing every node with another node's embedding raises the loss."""
    generator = torch.Generator().manual_seed(0)
    embeddings = torch.nn.functional.normalize(torch.randn(6, 8, generator=generator), dim=1)
    aligned_loss = symmetric_info_nce_loss(embeddings, embeddings, temperature=0.07)
    permuted_loss = symmetric_info_nce_loss(embeddings, embeddings.roll(1, dims=0), 0.07)
    assert aligned_loss < permuted_loss


def test_projection_head_rows_have_norm_at_most_one():
    """LeakyReLU after the l2 normalisation can only shrink a row."""
    set_global_seed(0)
    projections = CldgProjectionHead(embedding_dim=8)(torch.randn(10, 8))
    assert projections.shape == (10, 8)
    assert (projections.norm(dim=1) <= 1 + 1e-6).all()
