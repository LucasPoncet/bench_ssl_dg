"""Collapse one SSL period to a static, unlabelled graph."""

from dataclasses import replace

import torch
from torch import Tensor
from torch_geometric.utils import coalesce

from dygssl.dynamic_graph import DynamicGraph, GraphSnapshot
from dygssl.registry import INPUT_TRANSFORM_REGISTRY


@INPUT_TRANSFORM_REGISTRY.register("aggregated_snapshot")
class AggregatedSnapshot:
    """Merge stored edges and active node observations over the supplied period.

    Args:
        edge_aggregation: Unweighted union (`binary`), occurrence `count`, or `sum`/`mean`
            of observed weights. An unweighted occurrence has weight one.
        feature_aggregation: `mean_active`, `mean` (inactive steps count as zeros),
            `sum`, `max` or `last_active`. Never-active nodes receive zeros.

    Raises:
        ValueError: If an aggregation name is unknown.
    """

    def __init__(
        self, edge_aggregation: str = "binary", feature_aggregation: str = "mean_active"
    ) -> None:
        """Check the two independent reduction choices."""
        if edge_aggregation not in ("binary", "count", "sum", "mean"):
            raise ValueError(f"Unknown edge_aggregation: {edge_aggregation}")
        if feature_aggregation not in ("mean_active", "mean", "sum", "max", "last_active"):
            raise ValueError(f"Unknown feature_aggregation: {feature_aggregation}")
        self.edge_aggregation = edge_aggregation
        self.feature_aggregation = feature_aggregation

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Return one snapshot with the union of active nodes and no downstream targets."""
        edge_index, edge_weight = self._merge_edges(graph)
        active = torch.stack([snapshot.active_node_mask for snapshot in graph.snapshots])
        snapshot = GraphSnapshot(
            edge_index=edge_index,
            edge_weight=edge_weight,
            node_features=self._merge_features(graph, active),
            active_node_mask=active.any(dim=0),
            node_labels=None,
            node_values=None,
        )
        return replace(graph, snapshots=[snapshot])

    def _merge_edges(self, graph: DynamicGraph) -> tuple[Tensor, Tensor | None]:
        """Return unique long edges [2, E] and optional float weights [E]."""
        edges = torch.cat([snapshot.edge_index for snapshot in graph.snapshots], dim=1)
        if self.edge_aggregation == "binary":
            return coalesce(edges, num_nodes=graph.num_nodes), None
        weights = torch.cat(
            [
                snapshot.node_features.new_ones(snapshot.edge_index.shape[1])
                if self.edge_aggregation == "count" or snapshot.edge_weight is None
                else snapshot.edge_weight
                for snapshot in graph.snapshots
            ]
        )
        reduction = "mean" if self.edge_aggregation == "mean" else "sum"
        return coalesce(edges, weights, num_nodes=graph.num_nodes, reduce=reduction)

    def _merge_features(self, graph: DynamicGraph, active: Tensor) -> Tensor:
        """Reduce features using bool activity [T, N] to a float matrix [N, F]."""
        if self.feature_aggregation == "last_active":
            latest = torch.zeros_like(graph.snapshots[0].node_features)
            for snapshot in graph.snapshots:
                latest = torch.where(
                    snapshot.active_node_mask[:, None], snapshot.node_features, latest
                )
            return latest
        features = torch.stack([snapshot.node_features for snapshot in graph.snapshots])
        if self.feature_aggregation == "max":
            features.masked_fill_(~active[:, :, None], -torch.inf)
            return features.amax(dim=0).masked_fill(~active.any(dim=0)[:, None], 0)
        features.masked_fill_(~active[:, :, None], 0)
        if self.feature_aggregation == "mean":
            return features.mean(dim=0)
        total = features.sum(dim=0)
        if self.feature_aggregation == "sum":
            return total
        return total / active.sum(dim=0).clamp_min(1)[:, None]
