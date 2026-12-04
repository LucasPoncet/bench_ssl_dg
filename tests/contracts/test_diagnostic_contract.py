"""Contract test run on every registered diagnostic, paired with every registered backbone.

Construction rule: the diagnostic is built with `cls()` and the backbone with
`cls(num_features=graph.num_features)`.
"""

import math

import pytest
from registry_parametrization import registered_names

import dygssl.backbones  # noqa: F401  (importing the packages registers the components)
import dygssl.diagnostics  # noqa: F401
from dygssl.registry import BACKBONE_REGISTRY, DIAGNOSTIC_REGISTRY
from dygssl.seeding import set_global_seed


@pytest.mark.parametrize("backbone_name", registered_names(BACKBONE_REGISTRY))
@pytest.mark.parametrize("diagnostic_name", registered_names(DIAGNOSTIC_REGISTRY))
def test_diagnostic_returns_finite_float(
    diagnostic_name: str, backbone_name: str, tiny_dynamic_graph, seeded_generator
):
    """The diagnostic returns a finite Python float."""
    set_global_seed(0)
    backbone = BACKBONE_REGISTRY.get(backbone_name)(num_features=tiny_dynamic_graph.num_features)
    diagnostic = DIAGNOSTIC_REGISTRY.get(diagnostic_name)()
    diagnostic_value = diagnostic(backbone.eval(), tiny_dynamic_graph, seeded_generator)
    assert type(diagnostic_value) is float
    assert math.isfinite(diagnostic_value)
