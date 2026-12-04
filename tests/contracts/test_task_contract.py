"""Contract test run on every registered downstream task (DownstreamTask).

Construction rule: built with `cls()`; other constructor parameters have defaults.
"""

import pytest
import torch
from registry_parametrization import registered_names

import dygssl.tasks  # noqa: F401  (importing the package registers the tasks)
from dygssl.registry import TASK_REGISTRY
from dygssl.tasks.task_examples import TaskExamples

EMBEDDING_DIM = 8


def assert_examples_well_formed(examples: TaskExamples, target_kind: str) -> None:
    """Check the shapes and dtypes of one split's examples."""
    num_examples = examples.snapshot_indices.shape[0]
    assert examples.snapshot_indices.dtype == torch.long
    assert examples.snapshot_indices.ndim == 1
    assert examples.node_indices.dtype == torch.long
    assert examples.node_indices.ndim == 2 and examples.node_indices.shape[0] == num_examples
    assert examples.node_indices.shape[1] in (1, 2)
    if target_kind == "classification":
        assert examples.targets.dtype == torch.long and examples.targets.shape == (num_examples,)
    else:
        assert examples.targets.is_floating_point() and examples.targets.ndim == 2
        assert examples.targets.shape[0] == num_examples
    for subset_mask in examples.subset_masks.values():
        assert subset_mask.dtype == torch.bool and subset_mask.shape == (num_examples,)


@pytest.mark.parametrize("task_name", registered_names(TASK_REGISTRY))
def test_task_builds_well_formed_split(
    task_name: str, tiny_dynamic_graph, tiny_temporal_split, seeded_generator
):
    """Examples have the right shapes, and each split only uses its own period's snapshots."""
    task = TASK_REGISTRY.get(task_name)()
    assert task.name == task_name
    task_split = task.build_split(tiny_dynamic_graph, tiny_temporal_split, seeded_generator)
    periods = [
        (task_split.train, tiny_temporal_split.train_snapshot_indices),
        (task_split.val, tiny_temporal_split.val_snapshot_indices),
        (task_split.test, tiny_temporal_split.test_snapshot_indices),
    ]
    for examples, period_snapshot_indices in periods:
        assert_examples_well_formed(examples, task.target_kind)
        assert set(examples.snapshot_indices.tolist()) <= set(period_snapshot_indices)


@pytest.mark.parametrize("task_name", registered_names(TASK_REGISTRY))
def test_task_example_features_shape(
    task_name: str, tiny_dynamic_graph, tiny_temporal_split, seeded_generator
):
    """example_features maps [T, N, d] embeddings to [num_examples, feature_dim]."""
    task = TASK_REGISTRY.get(task_name)()
    task_split = task.build_split(tiny_dynamic_graph, tiny_temporal_split, seeded_generator)
    node_embeddings = torch.randn(
        len(tiny_dynamic_graph.snapshots),
        tiny_dynamic_graph.num_nodes,
        EMBEDDING_DIM,
        generator=seeded_generator,
    )
    example_features = task.example_features(node_embeddings, task_split.train)
    assert example_features.ndim == 2
    assert example_features.shape[0] == task_split.train.snapshot_indices.shape[0]
    assert task.output_dim(tiny_dynamic_graph) >= 1
