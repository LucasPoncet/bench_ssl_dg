"""Protocol for readout heads that map example features to predictions."""

from typing import Protocol

from torch import Tensor


class ReadoutHead(Protocol):
    """Small trainable head on top of example features. Implementations subclass nn.Module.

    Invariants:
        - `forward` maps [num_examples, input_dim] to [num_examples, output_dim] (logits or
          predicted values).
        - Fitted on training examples only (invariant A.5.2).
    """

    def __init__(self, input_dim: int, output_dim: int) -> None:
        """Create the head.

        Args:
            input_dim: Size of each example feature vector.
            output_dim: Number of outputs (classes or regression targets).
        """
        ...

    def forward(self, example_features: Tensor) -> Tensor:
        """Predict from example features.

        Args:
            example_features: Float tensor of shape [num_examples, input_dim].

        Returns:
            Float tensor of shape [num_examples, output_dim].
        """
        ...
