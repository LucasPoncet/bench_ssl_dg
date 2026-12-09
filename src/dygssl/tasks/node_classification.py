"""Dynamic node classification: predict a node's label at t + 1 from its embedding at t."""

import torch
from torch import Tensor

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import TASK_REGISTRY
from dygssl.tasks.task_examples import TaskExamples, TaskSplit
from dygssl.temporal_split import TemporalSplit


@TASK_REGISTRY.register("node_classification")
class NodeClassificationTask:
    """Examples (t, node): t and t + 1 in one period, node active and labelled at t + 1.

    Subsets: `label_switch` (labelled at t with a different label than at t + 1),
    `active_node` (active at t), `inactive_seen_node` (inactive at t, active at some
    snapshot < t), and `unseen_node` (never active at any snapshot <= t).
    """

    name = "node_classification"
    target_kind = "classification"

    def build_split(
        self, graph: DynamicGraph, temporal_split: TemporalSplit, generator: torch.Generator
    ) -> TaskSplit:
        """Build the examples of the three periods (deterministic; `generator` is unused)."""
        return TaskSplit(
            train=build_examples(graph, temporal_split.train_snapshot_indices),
            val=build_examples(graph, temporal_split.val_snapshot_indices),
            test=build_examples(graph, temporal_split.test_snapshot_indices),
        )

    def output_dim(self, graph: DynamicGraph) -> int:
        """Return the number of classes."""
        return graph.num_classes

    def example_features(self, node_embeddings: Tensor, examples: TaskExamples) -> Tensor:
        """Pick each example's node embedding at its snapshot.

        Args:
            node_embeddings: Float tensor of shape [num_snapshots, num_nodes, d].
            examples: The examples to featurise.

        Returns:
            Float tensor of shape [num_examples, d].
        """
        return node_embeddings[examples.snapshot_indices, examples.node_indices[:, 0]]


def build_examples(graph: DynamicGraph, period_snapshot_indices: list[int]) -> TaskExamples:
    """Build the examples whose input snapshot t and target snapshot t + 1 are both in the period.

    Args:
        graph: Full dynamic graph with node labels.
        period_snapshot_indices: Snapshot indices of one period.

    Returns:
        The period's examples (possibly empty).
    """
    labels = torch.stack([snapshot.node_labels for snapshot in graph.snapshots])
    active = torch.stack([snapshot.active_node_mask for snapshot in graph.snapshots])
    ever_active = active.int().cummax(dim=0).values.bool()
    period = set(period_snapshot_indices)
    rows = []
    for snapshot_idx in sorted(period):
        if snapshot_idx + 1 not in period:
            continue
        target_labels = labels[snapshot_idx + 1]
        nodes = (active[snapshot_idx + 1] & (target_labels >= 0)).nonzero().squeeze(1)
        current_labels = labels[snapshot_idx, nodes]
        is_currently_active = active[snapshot_idx, nodes]
        is_previously_seen = ever_active[snapshot_idx, nodes]
        rows.append(
            (
                torch.full_like(nodes, snapshot_idx),
                nodes,
                target_labels[nodes],
                (current_labels >= 0) & (current_labels != target_labels[nodes]),
                is_currently_active,
                is_previously_seen & ~is_currently_active,
                ~is_previously_seen,
            )
        )
    if not rows:
        empty = torch.zeros(0, dtype=torch.long, device=labels.device)
        empty_mask = empty.bool()
        rows = [(empty, empty, empty, empty_mask, empty_mask, empty_mask, empty_mask)]
    (
        snapshot_indices,
        node_indices,
        targets,
        label_switch,
        active_node,
        inactive_seen_node,
        unseen_node,
    ) = map(torch.cat, zip(*rows, strict=True))
    return TaskExamples(
        snapshot_indices=snapshot_indices,
        node_indices=node_indices.unsqueeze(1),
        targets=targets,
        subset_masks={
            "label_switch": label_switch,
            "active_node": active_node,
            "inactive_seen_node": inactive_seen_node,
            "unseen_node": unseen_node,
        },
    )
