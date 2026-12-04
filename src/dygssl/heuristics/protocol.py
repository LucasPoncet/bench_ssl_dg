"""Protocol for heuristic baselines that need no pretraining (EdgeBank, copy-last, last value)."""

from typing import Protocol

from torch import Tensor

from dygssl.dynamic_graph import DynamicGraph
from dygssl.tasks.task_examples import TaskExamples


class TaskHeuristic(Protocol):
    """Label-free or train-label-only baseline for one downstream task.

    Invariants:
        - `supported_task` is a TASK_REGISTRY name.
        - `predict` returns [num_examples, output_dim], the same format as a readout head.
        - Uses only training labels (from `train_examples`), never val/test targets.

    Attributes:
        supported_task: Registry name of the task the heuristic solves.
    """

    supported_task: str

    def predict(
        self, graph: DynamicGraph, train_examples: TaskExamples, examples: TaskExamples
    ) -> Tensor:
        """Predict the targets of `examples`.

        Args:
            graph: The full dynamic graph.
            train_examples: Training examples (the only labels the heuristic may use).
            examples: Examples to predict.

        Returns:
            Float tensor of shape [num_examples, output_dim].
        """
        ...
