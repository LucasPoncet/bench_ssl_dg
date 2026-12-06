"""Copy-last-label heuristic: predict that each node keeps its label at t (persistence floor)."""

import torch
from torch import Tensor
from torch.nn import functional

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import HEURISTIC_REGISTRY
from dygssl.tasks.task_examples import TaskExamples


@HEURISTIC_REGISTRY.register("copy_last_label")
class CopyLastLabelHeuristic:
    """Predict the label at t + 1 as the label at t; unlabelled nodes get the training majority."""

    supported_task = "node_classification"

    def predict(
        self, graph: DynamicGraph, train_examples: TaskExamples, examples: TaskExamples
    ) -> Tensor:
        """Return one-hot predictions of the current labels.

        Args:
            graph: Full dynamic graph (labels up to t are inputs).
            train_examples: Training examples; only their targets' majority class is used.
            examples: Examples to predict.

        Returns:
            Float tensor of shape [num_examples, num_classes].
        """
        labels = torch.stack([snapshot.node_labels for snapshot in graph.snapshots])
        current_labels = labels[examples.snapshot_indices, examples.node_indices[:, 0]]
        majority_class = (
            train_examples.targets.mode().values if train_examples.targets.numel() else 0
        )
        current_labels[current_labels < 0] = majority_class
        return functional.one_hot(current_labels, graph.num_classes).float()
