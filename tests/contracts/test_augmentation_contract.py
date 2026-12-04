"""Contract test run on every registered augmentation (GraphAugmentation).

Construction rule: built with `cls()`; other constructor parameters have defaults.
"""

import copy

import pytest
import torch
from graph_assertions import assert_graphs_equal
from registry_parametrization import registered_names

import dygssl.augmentations  # noqa: F401  (importing the package registers the components)
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import AUGMENTATION_REGISTRY


@pytest.mark.parametrize("augmentation_name", registered_names(AUGMENTATION_REGISTRY))
def test_augmentation_does_not_mutate_input(
    augmentation_name: str, tiny_dynamic_graph, seeded_generator
):
    """The input graph is unchanged after the call."""
    original_graph = copy.deepcopy(tiny_dynamic_graph)
    AUGMENTATION_REGISTRY.get(augmentation_name)()(tiny_dynamic_graph, seeded_generator)
    assert_graphs_equal(original_graph, tiny_dynamic_graph)


@pytest.mark.parametrize("augmentation_name", registered_names(AUGMENTATION_REGISTRY))
def test_augmentation_returns_valid_graph(
    augmentation_name: str, tiny_dynamic_graph, seeded_generator
):
    """The output is a DynamicGraph over the same global node set."""
    output_graph = AUGMENTATION_REGISTRY.get(augmentation_name)()(
        tiny_dynamic_graph, seeded_generator
    )
    assert isinstance(output_graph, DynamicGraph)
    assert output_graph.num_nodes == tiny_dynamic_graph.num_nodes


@pytest.mark.parametrize("augmentation_name", registered_names(AUGMENTATION_REGISTRY))
def test_augmentation_is_deterministic_for_a_seed(augmentation_name: str, tiny_dynamic_graph):
    """The same generator seed gives the same output."""
    component = AUGMENTATION_REGISTRY.get(augmentation_name)()
    first_output = component(tiny_dynamic_graph, torch.Generator().manual_seed(7))
    second_output = component(tiny_dynamic_graph, torch.Generator().manual_seed(7))
    assert_graphs_equal(first_output, second_output)
