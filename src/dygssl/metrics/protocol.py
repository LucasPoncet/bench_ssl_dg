"""Protocol for evaluation metrics."""

from typing import Literal, Protocol

from torch import Tensor


class Metric(Protocol):
    """Scores predictions against targets.

    Subset metrics (e.g. accuracy on label switches) are the same metric applied to the
    examples selected by a `TaskExamples.subset_masks` entry (assumption A21).

    Invariants:
        - Returns a Python float.
        - Only applied to tasks with the same `target_kind`.

    Attributes:
        target_kind: Kind of targets the metric scores.
    """

    target_kind: Literal["classification", "regression"]

    def __call__(self, predictions: Tensor, targets: Tensor) -> float:
        """Compute the metric.

        Args:
            predictions: Float tensor of shape [num_examples, output_dim].
            targets: Long tensor of shape [num_examples] (classification) or float tensor of
                shape [num_examples, target_dim] (regression).

        Returns:
            The metric value.
        """
        ...
