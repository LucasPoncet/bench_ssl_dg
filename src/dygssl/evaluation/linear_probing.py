"""Linear probing: train a readout head on the embeddings of a frozen backbone."""

import copy

import torch
from torch.nn import functional

from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph
from dygssl.evaluation.scoring import score_split
from dygssl.metrics.protocol import Metric
from dygssl.readout_heads.protocol import ReadoutHead
from dygssl.tasks.protocol import DownstreamTask
from dygssl.tasks.task_examples import TaskSplit

FEATURE_STD_FLOOR = 1e-6


def evaluate_by_linear_probing(
    backbone: DynamicGraphBackbone,
    readout_head: ReadoutHead,
    task: DownstreamTask,
    graph: DynamicGraph,
    task_split: TaskSplit,
    metrics: dict[str, Metric],
    num_epochs: int,
    learning_rate: float,
    weight_decay: float,
) -> dict[str, dict[str, float]]:
    """Fit `readout_head` on frozen embeddings and score it on every split and subset.

    Features are standardised with training-example statistics. The head is trained full-batch
    with Adam and cross-entropy on the training examples; the epoch with the lowest validation
    cross-entropy is kept (classification tasks only).

    Args:
        backbone: Pretrained encoder; kept frozen.
        readout_head: Untrained readout head.
        task: Downstream task that turns embeddings into example features.
        graph: Full dynamic graph (the backbone is causal, so row t only sees snapshots <= t).
        task_split: Training, validation and test examples.
        metrics: Metrics by registry name.
        num_epochs: Full-batch training epochs of the head.
        learning_rate: Adam learning rate.
        weight_decay: Adam weight decay.

    Returns:
        Metric values keyed by split (and subset), then by metric name, e.g.
        {"test": {"auroc": 0.9}, "test/label_switch": {"auroc": 0.6}}.

    Raises:
        ValueError: If there are no training or no validation examples.
    """
    if task_split.train.targets.numel() == 0 or task_split.val.targets.numel() == 0:
        raise ValueError("Linear probing needs training and validation examples.")
    backbone.eval()
    with torch.no_grad():
        node_embeddings = backbone(graph)
    features = {
        split_name: task.example_features(node_embeddings, getattr(task_split, split_name))
        for split_name in ("train", "val", "test")
    }
    mean, std = (
        features["train"].mean(dim=0),
        features["train"].std(dim=0, correction=0).clamp(FEATURE_STD_FLOOR),
    )
    features = {name: (values - mean) / std for name, values in features.items()}
    optimizer = torch.optim.Adam(
        readout_head.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    best_validation_loss, best_weights = float("inf"), None
    for _ in range(num_epochs):
        optimizer.zero_grad()
        functional.cross_entropy(
            readout_head(features["train"]), task_split.train.targets
        ).backward()
        optimizer.step()
        with torch.no_grad():
            validation_loss = functional.cross_entropy(
                readout_head(features["val"]), task_split.val.targets
            ).item()
        if validation_loss < best_validation_loss:
            best_validation_loss, best_weights = (
                validation_loss,
                copy.deepcopy(readout_head.state_dict()),
            )
    readout_head.load_state_dict(best_weights)
    with torch.no_grad():
        return {
            **score_split("val", readout_head(features["val"]), task_split.val, metrics),
            **score_split("test", readout_head(features["test"]), task_split.test, metrics),
        }
