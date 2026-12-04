"""Data containers for discrete-time dynamic graphs: GraphSnapshot and DynamicGraph.

All snapshots share one fixed global node set; `active_node_mask` says which nodes exist at
each time step (assumption A6).
"""

from dataclasses import dataclass, replace

import torch
from torch import Tensor

NO_LABEL = -1


@dataclass(frozen=True)
class GraphSnapshot:
    """One discrete time step of a dynamic graph over a fixed global node set.

    Attributes:
        edge_index: Long tensor of shape [2, num_edges_at_t].
        edge_weight: Float tensor of shape [num_edges_at_t], or None.
        node_features: Float tensor of shape [num_nodes, num_features].
        active_node_mask: Bool tensor of shape [num_nodes]; True if the node exists at this
            time step.
        node_labels: Long tensor of shape [num_nodes], or None; -1 means no label at this time
            step.
        node_values: Float tensor of shape [num_nodes, num_values], or None; quantities to
            forecast (e.g. traffic speed).
    """

    edge_index: Tensor
    edge_weight: Tensor | None
    node_features: Tensor
    active_node_mask: Tensor
    node_labels: Tensor | None
    node_values: Tensor | None


@dataclass(frozen=True)
class DynamicGraph:
    """Discrete-time dynamic graph: an ordered sequence of snapshots.

    Attributes:
        name: Name of the graph (usually the dataset registry name).
        snapshots: Snapshots in time order; index t is time step t.
        num_nodes: Size of the fixed global node set.
        num_features: Number of node features, identical in every snapshot.
        num_classes: Number of node classes; 0 if the graph has no node labels.

    Raises:
        ValueError: At construction, if a snapshot has a wrong shape or dtype.
    """

    name: str
    snapshots: list[GraphSnapshot]
    num_nodes: int
    num_features: int
    num_classes: int

    def __post_init__(self) -> None:
        """Validate the shapes and dtypes of every snapshot."""
        if not self.snapshots:
            raise ValueError(f"DynamicGraph '{self.name}' has no snapshots.")
        for snapshot_index, snapshot in enumerate(self.snapshots):
            _validate_snapshot(snapshot, snapshot_index, self.num_nodes, self.num_features)

    def to(self, device: torch.device) -> "DynamicGraph":
        """Return a copy of this graph with every tensor moved to `device`.

        Args:
            device: Target device.

        Returns:
            A new DynamicGraph on `device`.
        """
        return replace(
            self, snapshots=[_snapshot_to_device(snapshot, device) for snapshot in self.snapshots]
        )

    def up_to(self, last_snapshot_index: int) -> "DynamicGraph":
        """Return the graph restricted to snapshots 0 to `last_snapshot_index` included.

        Args:
            last_snapshot_index: Index of the last snapshot to keep.

        Returns:
            A new DynamicGraph with `snapshots[0 : last_snapshot_index + 1]`.

        Raises:
            ValueError: If `last_snapshot_index` is outside [0, num_snapshots - 1].
        """
        num_snapshots = len(self.snapshots)
        if not 0 <= last_snapshot_index < num_snapshots:
            raise ValueError(
                f"last_snapshot_index must be in [0, {num_snapshots - 1}], "
                f"got {last_snapshot_index}."
            )
        return replace(self, snapshots=self.snapshots[: last_snapshot_index + 1])


def _snapshot_to_device(snapshot: GraphSnapshot, device: torch.device) -> GraphSnapshot:
    """Return a copy of `snapshot` with every tensor moved to `device`."""
    return GraphSnapshot(
        edge_index=snapshot.edge_index.to(device),
        edge_weight=None if snapshot.edge_weight is None else snapshot.edge_weight.to(device),
        node_features=snapshot.node_features.to(device),
        active_node_mask=snapshot.active_node_mask.to(device),
        node_labels=None if snapshot.node_labels is None else snapshot.node_labels.to(device),
        node_values=None if snapshot.node_values is None else snapshot.node_values.to(device),
    )


def _validate_snapshot(
    snapshot: GraphSnapshot, snapshot_index: int, num_nodes: int, num_features: int
) -> None:
    """Raise ValueError with a clear message if `snapshot` breaks the GraphSnapshot contract."""
    where = f"snapshot {snapshot_index}"
    _check_tensor(snapshot.edge_index, f"{where}.edge_index", torch.long, 2)
    if snapshot.edge_index.shape[0] != 2:
        raise ValueError(f"{where}.edge_index must have shape [2, num_edges].")
    num_edges = snapshot.edge_index.shape[1]
    if num_edges > 0 and (snapshot.edge_index.min() < 0 or snapshot.edge_index.max() >= num_nodes):
        raise ValueError(f"{where}.edge_index has node indices outside [0, {num_nodes - 1}].")
    if snapshot.edge_weight is not None:
        _check_tensor(snapshot.edge_weight, f"{where}.edge_weight", None, 1, (num_edges,))
        _check_floating(snapshot.edge_weight, f"{where}.edge_weight")
    _check_tensor(
        snapshot.node_features, f"{where}.node_features", None, 2, (num_nodes, num_features)
    )
    _check_floating(snapshot.node_features, f"{where}.node_features")
    _check_tensor(
        snapshot.active_node_mask, f"{where}.active_node_mask", torch.bool, 1, (num_nodes,)
    )
    if snapshot.node_labels is not None:
        _check_tensor(snapshot.node_labels, f"{where}.node_labels", torch.long, 1, (num_nodes,))
    if snapshot.node_values is not None:
        _check_tensor(snapshot.node_values, f"{where}.node_values", None, 2)
        _check_floating(snapshot.node_values, f"{where}.node_values")
        if snapshot.node_values.shape[0] != num_nodes:
            raise ValueError(f"{where}.node_values must have {num_nodes} rows.")


def _check_tensor(
    value: Tensor,
    field_name: str,
    expected_dtype: torch.dtype | None,
    expected_ndim: int,
    expected_shape: tuple[int, ...] | None = None,
) -> None:
    """Raise ValueError if `value` is not a tensor of the expected dtype, rank and shape."""
    if not isinstance(value, Tensor):
        raise ValueError(f"{field_name} must be a torch.Tensor, got {type(value).__name__}.")
    if expected_dtype is not None and value.dtype != expected_dtype:
        raise ValueError(f"{field_name} must have dtype {expected_dtype}, got {value.dtype}.")
    if value.ndim != expected_ndim:
        raise ValueError(f"{field_name} must have {expected_ndim} dimensions, got {value.ndim}.")
    if expected_shape is not None and tuple(value.shape) != expected_shape:
        raise ValueError(
            f"{field_name} must have shape {list(expected_shape)}, got {list(value.shape)}."
        )


def _check_floating(value: Tensor, field_name: str) -> None:
    """Raise ValueError if `value` does not have a floating-point dtype."""
    if not value.is_floating_point():
        raise ValueError(f"{field_name} must have a floating-point dtype, got {value.dtype}.")
