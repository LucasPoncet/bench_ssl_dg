"""Contract test run on every registered metric (Metric).

Construction rule: built with `cls()`.
"""

import pytest
import torch
from registry_parametrization import registered_names

import dygssl.metrics  # noqa: F401  (importing the package registers the metrics)
from dygssl.registry import METRIC_REGISTRY

NUM_EXAMPLES = 10
NUM_CLASSES = 2
TARGET_DIM = 1


def build_predictions_and_targets(
    target_kind: str, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random predictions and targets of the given kind, with both classes present."""
    if target_kind == "classification":
        predictions = torch.randn(NUM_EXAMPLES, NUM_CLASSES, generator=generator)
        targets = torch.arange(NUM_EXAMPLES) % NUM_CLASSES
        return predictions, targets
    predictions = torch.randn(NUM_EXAMPLES, TARGET_DIM, generator=generator)
    targets = torch.randn(NUM_EXAMPLES, TARGET_DIM, generator=generator)
    return predictions, targets


@pytest.mark.parametrize("metric_name", registered_names(METRIC_REGISTRY))
def test_metric_returns_python_float(metric_name: str, seeded_generator):
    """The metric returns a Python float on targets of its own kind."""
    metric = METRIC_REGISTRY.get(metric_name)()
    assert metric.target_kind in ("classification", "regression")
    predictions, targets = build_predictions_and_targets(metric.target_kind, seeded_generator)
    metric_value = metric(predictions, targets)
    assert type(metric_value) is float
