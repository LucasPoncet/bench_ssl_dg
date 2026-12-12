"""Check which original snapshots reach the two SSL inputs."""

from dataclasses import replace

import pytest
from omegaconf import OmegaConf

from dygssl.experiment_setup import prepare_pretraining_graphs


@pytest.mark.parametrize("context", [0, 1, 1000])
def test_identity_preserves_chronological_context(
    tiny_dynamic_graph, tiny_temporal_split, seeded_generator, context
):
    """The DELOS suffix and DGCN full prefix both end before the test period."""
    train, validation = prepare_pretraining_graphs(
        tiny_dynamic_graph,
        tiny_temporal_split,
        OmegaConf.create({"name": "identity"}),
        context,
        seeded_generator,
    )
    assert train.snapshots == tiny_dynamic_graph.snapshots[:2]
    assert validation.snapshots == tiny_dynamic_graph.snapshots[max(0, 2 - context) : 3]


def test_static_transform_never_receives_other_periods(
    tiny_dynamic_graph, tiny_temporal_split, seeded_generator, monkeypatch
):
    """Inspect the input to each reduction, not just its last output snapshot."""
    periods = []

    def record_period(graph, generator):
        periods.append(graph.snapshots)
        return replace(graph, snapshots=graph.snapshots[-1:])

    monkeypatch.setattr("dygssl.experiment_setup.build_component", lambda *args: record_period)
    train, validation = prepare_pretraining_graphs(
        tiny_dynamic_graph,
        tiny_temporal_split,
        OmegaConf.create({"name": "last_snapshot"}),
        1000,
        seeded_generator,
    )
    snapshots = tiny_dynamic_graph.snapshots
    assert periods == [snapshots[:2], snapshots[2:3]]
    assert train.snapshots == [snapshots[1]]
    assert validation.snapshots == [snapshots[2]]
