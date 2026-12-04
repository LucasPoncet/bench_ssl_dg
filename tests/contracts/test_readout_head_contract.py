"""Contract test run on every registered readout head (ReadoutHead).

Construction rule: built with `cls(input_dim=..., output_dim=...)`, as in the Protocol.
"""

import pytest
import torch
from registry_parametrization import registered_names

import dygssl.readout_heads  # noqa: F401  (importing the package registers the heads)
from dygssl.registry import READOUT_HEAD_REGISTRY

NUM_EXAMPLES = 5
INPUT_DIM = 8
OUTPUT_DIM = 3


@pytest.mark.parametrize("readout_head_name", registered_names(READOUT_HEAD_REGISTRY))
def test_readout_head_output_shape(readout_head_name: str, seeded_generator):
    """Output has shape [num_examples, output_dim]."""
    readout_head = READOUT_HEAD_REGISTRY.get(readout_head_name)(
        input_dim=INPUT_DIM, output_dim=OUTPUT_DIM
    )
    example_features = torch.randn(NUM_EXAMPLES, INPUT_DIM, generator=seeded_generator)
    predictions = readout_head(example_features)
    assert tuple(predictions.shape) == (NUM_EXAMPLES, OUTPUT_DIM)
