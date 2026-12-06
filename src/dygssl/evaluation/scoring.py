"""Score predictions with every metric, on all examples and on each subset."""

from torch import Tensor

from dygssl.metrics.protocol import Metric
from dygssl.tasks.task_examples import TaskExamples


def score_split(
    split_name: str, predictions: Tensor, examples: TaskExamples, metrics: dict[str, Metric]
) -> dict[str, dict[str, float]]:
    """Score one split overall and per subset.

    Args:
        split_name: "val" or "test".
        predictions: Float tensor of shape [num_examples, output_dim].
        examples: The split's examples.
        metrics: Metrics by registry name.

    Returns:
        {split_name: {metric: value}, f"{split_name}/{subset}": {metric: value}, ...}.
    """
    scores = {split_name: score(predictions, examples.targets, metrics)}
    for subset_name, mask in examples.subset_masks.items():
        scores[f"{split_name}/{subset_name}"] = score(
            predictions[mask], examples.targets[mask], metrics
        )
    return scores


def score(predictions: Tensor, targets: Tensor, metrics: dict[str, Metric]) -> dict[str, float]:
    """Return every metric's value, plus the number of examples scored."""
    values = {name: metric(predictions, targets) for name, metric in metrics.items()}
    return {**values, "num_examples": targets.shape[0]}
