"""Check temporal controls and static inputs against the original SSL split."""

import pytest
import torch
from omegaconf import OmegaConf

from dygssl.experiment_setup import prepare_pretraining_graphs
from dygssl.input_transforms.context_window import ContextWindow
from dygssl.input_transforms.temporal_shuffle import TemporalShuffle


@pytest.mark.parametrize("k", [1, 2, 4, 10])
def test_training_suffix(tiny_dynamic_graph, seeded_generator, k):
    """A long window keeps the full period; shorter ones keep its original order."""
    window = ContextWindow(k)(tiny_dynamic_graph, seeded_generator)
    assert window.snapshots == tiny_dynamic_graph.snapshots[-k:]


@pytest.mark.parametrize("k", [0, -1, 2.5, True])
def test_invalid_window(k):
    """A non-positive or fractional window cannot select a suffix."""
    with pytest.raises(ValueError, match="positive integer"):
        ContextWindow(k)


def test_shuffle_uses_supplied_generator(tiny_dynamic_graph, seeded_generator):
    """Shuffle whole snapshots, not their edges, features or targets independently."""
    order = torch.randperm(4, generator=seeded_generator.clone_state()).tolist()
    shuffled = TemporalShuffle()(tiny_dynamic_graph, seeded_generator)
    assert shuffled.snapshots == [tiny_dynamic_graph.snapshots[index] for index in order]


@pytest.mark.parametrize(
    ("config", "train_indices", "validation_indices"),
    [
        ({"name": "last_snapshot"}, [1], [2]),
        ({"name": "context_window", "k": 1}, [1], [1, 2]),
        ({"name": "temporal_shuffle"}, [1, 0], [0, 1, 2]),
    ],
)
def test_transformed_periods(
    tiny_dynamic_graph, tiny_temporal_split, config, train_indices, validation_indices
):
    """Seed 1 swaps the training pair but validation stays in chronological order."""
    train, validation = prepare_pretraining_graphs(
        tiny_dynamic_graph,
        tiny_temporal_split,
        OmegaConf.create(config),
        99,
        torch.Generator().manual_seed(1),
    )
    snapshots = tiny_dynamic_graph.snapshots
    assert train.snapshots == [snapshots[index] for index in train_indices]
    assert validation.snapshots == [snapshots[index] for index in validation_indices]


def test_negative_validation_context(tiny_dynamic_graph, tiny_temporal_split, seeded_generator):
    """A bad context must not silently truncate the validation period."""
    with pytest.raises(ValueError, match="validation_context_snapshots"):
        prepare_pretraining_graphs(
            tiny_dynamic_graph,
            tiny_temporal_split,
            OmegaConf.create({"name": "context_window"}),
            -1,
            seeded_generator,
        )


def test_aggregate_periods_separately(tiny_dynamic_graph, tiny_temporal_split, seeded_generator):
    """Even a large context never contributes train features to the validation aggregate."""
    train, validation = prepare_pretraining_graphs(
        tiny_dynamic_graph,
        tiny_temporal_split,
        OmegaConf.create({"name": "aggregated_snapshot"}),
        99,
        seeded_generator,
    )
    first, second, third, _ = tiny_dynamic_graph.snapshots
    assert len(train.snapshots) == len(validation.snapshots) == 1
    expected = (first.node_features + second.node_features) / 2
    expected[~first.active_node_mask] = second.node_features[~first.active_node_mask]
    torch.testing.assert_close(train.snapshots[0].node_features, expected)
    torch.testing.assert_close(validation.snapshots[0].node_features, third.node_features)
