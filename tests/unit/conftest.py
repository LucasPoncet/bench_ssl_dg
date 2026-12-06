"""Unit-test fixtures shared by several test files (the tiny graph lives in tests/conftest.py)."""

import pytest

from dygssl.backbones.delos import DelosBackbone
from dygssl.seeding import set_global_seed


@pytest.fixture
def small_delos_backbone(tiny_dynamic_graph) -> DelosBackbone:
    """A one-layer DELOS backbone for the tiny graph, seeded and in eval mode (no dropout)."""
    set_global_seed(0)
    return DelosBackbone(num_features=tiny_dynamic_graph.num_features, depth=1, mlp_dim=16).eval()
