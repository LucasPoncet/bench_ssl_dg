"""Fine-tuning: train the backbone and the readout head together on the downstream task."""

import torch

from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph
from dygssl.metrics.protocol import Metric
from dygssl.readout_heads.protocol import ReadoutHead
from dygssl.tasks.protocol import DownstreamTask
from dygssl.tasks.task_examples import TaskSplit


def evaluate_by_fine_tuning(
    backbone: DynamicGraphBackbone,
    readout_head: ReadoutHead,
    task: DownstreamTask,
    graph: DynamicGraph,
    task_split: TaskSplit,
    metrics: dict[str, Metric],
    generator: torch.Generator,
) -> dict[str, dict[str, float]]:
    """Train backbone and head jointly and score them on every split and subset.

    Args:
        backbone: Pretrained encoder; updated in place.
        readout_head: Untrained readout head.
        task: Downstream task that turns embeddings into example features.
        graph: Full dynamic graph.
        task_split: Training, validation and test examples.
        metrics: Metrics by registry name.
        generator: Source of all randomness.

    Returns:
        Metric values keyed by split (and subset), then by metric name, in the same format
        as `evaluate_by_linear_probing`.

    Raises:
        NotImplementedError: Always, until fine-tuning is implemented (task board INF-05).
    """
    raise NotImplementedError(
        "Train backbone + head on train examples only (backbone gets its own learning rate); "
        "select the epoch on val examples only; score val and test overall and per subset_mask."
    )
