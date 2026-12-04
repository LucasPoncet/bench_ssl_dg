"""Contract test run on every registered heuristic (TaskHeuristic).

Construction rule: the heuristic and its supported task are built with `cls()`.
"""

import pytest
from registry_parametrization import registered_names

import dygssl.heuristics  # noqa: F401  (importing the packages registers the components)
import dygssl.tasks  # noqa: F401
from dygssl.registry import HEURISTIC_REGISTRY, TASK_REGISTRY


@pytest.mark.parametrize("heuristic_name", registered_names(HEURISTIC_REGISTRY))
def test_heuristic_supports_registered_task(heuristic_name: str):
    """supported_task is a TASK_REGISTRY name."""
    heuristic = HEURISTIC_REGISTRY.get(heuristic_name)()
    assert heuristic.supported_task in TASK_REGISTRY.names()


@pytest.mark.parametrize("heuristic_name", registered_names(HEURISTIC_REGISTRY))
def test_heuristic_output_shape(
    heuristic_name: str, tiny_dynamic_graph, tiny_temporal_split, seeded_generator
):
    """Predictions have shape [num_examples, output_dim], like a readout head."""
    heuristic = HEURISTIC_REGISTRY.get(heuristic_name)()
    task = TASK_REGISTRY.get(heuristic.supported_task)()
    task_split = task.build_split(tiny_dynamic_graph, tiny_temporal_split, seeded_generator)
    predictions = heuristic.predict(tiny_dynamic_graph, task_split.train, task_split.test)
    expected_shape = (
        task_split.test.snapshot_indices.shape[0],
        task.output_dim(tiny_dynamic_graph),
    )
    assert tuple(predictions.shape) == expected_shape
