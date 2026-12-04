"""Contract test run on every registered dataset (DynamicGraphDataset).

Construction rule: a dataset is built with `cls()`. Datasets whose files are missing under
DATA_ROOT raise FileNotFoundError and are skipped; synthetic datasets always run.
"""

import os
from pathlib import Path

import pytest
from registry_parametrization import registered_names

import dygssl.datasets  # noqa: F401  (importing the package registers the datasets)
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import DATASET_REGISTRY


@pytest.mark.parametrize("dataset_name", registered_names(DATASET_REGISTRY))
def test_dataset_loads_valid_dynamic_graph(dataset_name: str) -> None:
    """The dataset loads a DynamicGraph whose __post_init__ validation passed."""
    dataset = DATASET_REGISTRY.get(dataset_name)()
    data_root = Path(os.environ.get("DATA_ROOT", "data"))
    try:
        graph = dataset.load(data_root)
    except FileNotFoundError:
        pytest.skip(f"Files of dataset '{dataset_name}' are not under {data_root}")
    assert dataset.name == dataset_name
    assert isinstance(graph, DynamicGraph)
