"""Linear readout head: one affine layer from example features to logits."""

from torch import Tensor, nn

from dygssl.registry import READOUT_HEAD_REGISTRY


@READOUT_HEAD_REGISTRY.register("linear")
class LinearReadoutHead(nn.Module):
    """Affine map from example features to logits (or predicted values).

    Args:
        input_dim: Size of each example feature vector.
        output_dim: Number of outputs.
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        """Create the linear layer."""
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, example_features: Tensor) -> Tensor:
        """Map float [num_examples, input_dim] to float [num_examples, output_dim]."""
        return self.linear(example_features)
