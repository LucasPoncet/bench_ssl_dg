"""Protocol for downstream tasks: build labelled examples and turn embeddings into features."""

from typing import Literal, Protocol

import torch
from torch import Tensor

from dygssl.dynamic_graph import DynamicGraph
from dygssl.tasks.task_examples import TaskExamples, TaskSplit
from dygssl.temporal_split import TemporalSplit


class DownstreamTask(Protocol):
    """A downstream task (node classification, link prediction, forecasting).

    Invariants:
        - Training examples only use training-period snapshots (and likewise for val/test).
        - `targets` is long [num_examples] for classification, float [num_examples,
          target_dim] for regression.
        - `example_features` maps node_embeddings [num_snapshots, num_nodes, d] to
          [num_examples, feature_dim].
        - All randomness (e.g. negative sampling) comes from `generator`.

    Attributes:
        name: The task's registry name.
        target_kind: Whether targets are class indices or real values.
    """

    name: str
    target_kind: Literal["classification", "regression"]

    def build_split(
        self, graph: DynamicGraph, temporal_split: TemporalSplit, generator: torch.Generator
    ) -> TaskSplit:
        """Build the training, validation and test examples.

        Args:
            graph: The full dynamic graph.
            temporal_split: Which snapshots belong to each period.
            generator: Source of all randomness.

        Returns:
            The examples of the three splits.
        """
        ...

    def output_dim(self, graph: DynamicGraph) -> int:
        """Return the number of outputs a readout head needs (classes or target_dim)."""
        ...

    def example_features(self, node_embeddings: Tensor, examples: TaskExamples) -> Tensor:
        """Turn node embeddings into one feature vector per example.

        Link prediction combines the pair of node embeddings here, e.g. Hadamard product.

        Args:
            node_embeddings: Float tensor of shape [num_snapshots, num_nodes, d].
            examples: The examples to featurise.

        Returns:
            Float tensor of shape [num_examples, feature_dim].
        """
        ...
