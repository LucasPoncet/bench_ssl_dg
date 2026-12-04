"""Containers for the labelled examples of a downstream task: TaskExamples and TaskSplit."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class TaskExamples:
    """Labelled examples of one split of one downstream task.

    Attributes:
        snapshot_indices: Long tensor of shape [num_examples]; the embeddings of this snapshot
            are used for the example.
        node_indices: Long tensor of shape [num_examples, nodes_per_example] (1 for node
            tasks, 2 for links).
        targets: Long tensor of shape [num_examples] (classification) or float tensor of shape
            [num_examples, target_dim] (regression).
        subset_masks: Bool tensors of shape [num_examples], keyed by subset name, e.g.
            {"label_switch": ..., "unseen_node": ...}.
    """

    snapshot_indices: Tensor
    node_indices: Tensor
    targets: Tensor
    subset_masks: dict[str, Tensor]


@dataclass(frozen=True)
class TaskSplit:
    """Training, validation and test examples of one downstream task.

    Attributes:
        train: Examples whose snapshots are in the training period.
        val: Examples whose snapshots are in the validation period.
        test: Examples whose snapshots are in the test period.
    """

    train: TaskExamples
    val: TaskExamples
    test: TaskExamples
