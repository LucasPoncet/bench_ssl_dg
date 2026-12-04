"""Linear probing: train a readout head on the embeddings of a frozen backbone."""

import torch

from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph
from dygssl.metrics.protocol import Metric
from dygssl.readout_heads.protocol import ReadoutHead
from dygssl.tasks.protocol import DownstreamTask
from dygssl.tasks.task_examples import TaskSplit


def evaluate_by_linear_probing(
    backbone: DynamicGraphBackbone,
    readout_head: ReadoutHead,
    task: DownstreamTask,
    graph: DynamicGraph,
    task_split: TaskSplit,
    metrics: dict[str, Metric],
    generator: torch.Generator,
) -> dict[str, dict[str, float]]:
    """Fit `readout_head` on frozen embeddings and score it on every split and subset.

    Args:
        backbone: Pretrained encoder; kept frozen.
        readout_head: Untrained readout head.
        task: Downstream task that turns embeddings into example features.
        graph: Full dynamic graph.
        task_split: Training, validation and test examples.
        metrics: Metrics by registry name.
        generator: Source of all randomness.

    Returns:
        Metric values keyed by split (and subset), then by metric name, e.g.
        {"test": {"accuracy": 0.9}, "test/label_switch": {"accuracy": 0.6}}.

    Raises:
        NotImplementedError: Always, until linear probing is implemented (task board INF-04).
    """
    raise NotImplementedError(
        "Compute embeddings once under torch.no_grad(); fit the head on train examples only; "
        "select the epoch on val examples only; score val and test overall and per subset_mask."
    )
