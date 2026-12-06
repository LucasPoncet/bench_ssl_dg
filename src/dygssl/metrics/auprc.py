"""Average precision (area under the PR curve) for binary classification (positive class = 1)."""

from sklearn.metrics import average_precision_score
from torch import Tensor

from dygssl.registry import METRIC_REGISTRY


@METRIC_REGISTRY.register("auprc")
class AUPRCMetric:
    """Average precision (area under the PR curve); NaN when the targets hold a single class."""

    target_kind = "classification"

    def __call__(self, predictions: Tensor, targets: Tensor) -> float:
        """Score the positive-class probability.

        Args:
            predictions: Float tensor of shape [num_examples, 2] (logits).
            targets: Long tensor of shape [num_examples] with values in {0, 1}.

        Returns:
            The metric value, or NaN if only one class is present.
        """
        labels = targets.cpu().numpy()
        if len(set(labels.tolist())) < 2:
            return float("nan")
        positive_scores = predictions.softmax(dim=-1)[:, 1].detach().cpu().numpy()
        return float(average_precision_score(labels, positive_scores))
