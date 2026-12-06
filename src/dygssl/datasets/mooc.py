"""MOOC (JODIE): student-course interactions binned into snapshots, with dropout state labels.

Source: Kumar et al., "Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks"
(JODIE), KDD 2019, file http://snap.stanford.edu/jodie/mooc.csv. Binning and labels follow the
DELOS repository (`src/custom_codes/jodie_dataset.py`, `state` label mode).

Deviations from the DELOS repository:
    - Node features are 6 local statistics per (snapshot, node): log(1 + number of events),
      log(1 + degree), and the mean of the 4 event features. DELOS uses 8 graph statistics plus
      the mean event features.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dygssl.dynamic_graph import NO_LABEL, DynamicGraph, GraphSnapshot
from dygssl.registry import DATASET_REGISTRY

NUM_EVENT_FEATURES = 4


@DATASET_REGISTRY.register("mooc")
class MoocDataset:
    """MOOC binned into `num_bins` equal-width snapshots over a fixed user + course node set.

    Nodes 0..num_users-1 are students, the next ones are course items. A node is active in a
    snapshot if it has at least one interaction there. Students carry a cumulative dropout label
    (1 from the snapshot of their first dropout event onward, else 0); course items carry -1.

    Args:
        num_bins: Number of snapshots.
    """

    name = "mooc"

    def __init__(self, num_bins: int = 30) -> None:
        """Store the number of snapshots."""
        self.num_bins = num_bins

    def load(self, data_root: Path) -> DynamicGraph:
        """Read `data_root/mooc/mooc.csv` and bin it into a DynamicGraph.

        Args:
            data_root: Root data folder (DATA_ROOT).

        Returns:
            The dynamic graph: 30 snapshots by default, 6 node features, 2 classes.

        Raises:
            FileNotFoundError: If the CSV is missing (run scripts/download_datasets.py mooc).
        """
        events = pd.read_csv(Path(data_root) / "mooc" / "mooc.csv", header=None, skiprows=1)
        events = events.to_numpy()
        user_ids = events[:, 0].astype(np.int64)
        num_users = int(user_ids.max()) + 1
        item_node_ids = num_users + events[:, 1].astype(np.int64)
        num_nodes = int(item_node_ids.max()) + 1
        bin_ids = equal_width_bins(events[:, 2], self.num_bins)
        node_labels = cumulative_state_labels(
            user_ids, bin_ids, events[:, 3] == 1, num_users, num_nodes, self.num_bins
        )
        snapshots = [
            build_snapshot(
                user_ids[bin_ids == bin_idx],
                item_node_ids[bin_ids == bin_idx],
                events[bin_ids == bin_idx, 4:].astype(np.float32),
                node_labels[bin_idx],
                num_nodes,
            )
            for bin_idx in range(self.num_bins)
        ]
        return DynamicGraph(
            name=self.name,
            snapshots=snapshots,
            num_nodes=num_nodes,
            num_features=2 + NUM_EVENT_FEATURES,
            num_classes=2,
        )


def equal_width_bins(timestamps: np.ndarray, num_bins: int) -> np.ndarray:
    """Assign each timestamp to one of `num_bins` equal-width bins over [min, max].

    Args:
        timestamps: Float array of shape [num_events].
        num_bins: Number of bins.

    Returns:
        Int64 array of shape [num_events] with values in [0, num_bins - 1].
    """
    start = timestamps.min()
    span = max(timestamps.max() - start, 1.0)
    bin_ids = ((timestamps - start) / span * num_bins).astype(np.int64)
    return np.clip(bin_ids, 0, num_bins - 1)


def cumulative_state_labels(
    user_ids: np.ndarray,
    bin_ids: np.ndarray,
    is_state_change: np.ndarray,
    num_users: int,
    num_nodes: int,
    num_bins: int,
) -> np.ndarray:
    """Label each student 1 from the bin of its first state-change event onward, else 0.

    Args:
        user_ids: Int array of shape [num_events].
        bin_ids: Int array of shape [num_events].
        is_state_change: Bool array of shape [num_events]; True for dropout events.
        num_users: Number of students (nodes 0..num_users-1).
        num_nodes: Total number of nodes; non-student nodes get -1.
        num_bins: Number of snapshots.

    Returns:
        Int64 array of shape [num_bins, num_nodes].
    """
    first_dropout_bin = np.full(num_users, num_bins, dtype=np.int64)
    np.minimum.at(first_dropout_bin, user_ids[is_state_change], bin_ids[is_state_change])
    labels = np.full((num_bins, num_nodes), NO_LABEL, dtype=np.int64)
    labels[:, :num_users] = np.arange(num_bins)[:, None] >= first_dropout_bin[None, :]
    return labels


def build_snapshot(
    user_ids: np.ndarray,
    item_node_ids: np.ndarray,
    event_features: np.ndarray,
    node_labels: np.ndarray,
    num_nodes: int,
) -> GraphSnapshot:
    """Build one snapshot from the events of one bin.

    Args:
        user_ids: Int array of shape [num_events_in_bin].
        item_node_ids: Int array of shape [num_events_in_bin] (already offset by num_users).
        event_features: Float array of shape [num_events_in_bin, 4].
        node_labels: Int array of shape [num_nodes].
        num_nodes: Size of the global node set.

    Returns:
        A GraphSnapshot with undirected, de-duplicated user-item edges stored in both directions.
    """
    unique_pairs = np.unique(np.stack([user_ids, item_node_ids], axis=1), axis=0)
    sources = np.concatenate([unique_pairs[:, 0], unique_pairs[:, 1]])
    targets = np.concatenate([unique_pairs[:, 1], unique_pairs[:, 0]])
    event_counts = np.bincount(np.concatenate([user_ids, item_node_ids]), minlength=num_nodes)
    degrees = np.bincount(sources, minlength=num_nodes)
    feature_sums = np.zeros((num_nodes, NUM_EVENT_FEATURES), dtype=np.float32)
    np.add.at(feature_sums, user_ids, event_features)
    np.add.at(feature_sums, item_node_ids, event_features)
    mean_event_features = feature_sums / np.maximum(event_counts, 1)[:, None]
    node_features = np.concatenate(
        [np.log1p(event_counts)[:, None], np.log1p(degrees)[:, None], mean_event_features], axis=1
    )
    return GraphSnapshot(
        edge_index=torch.from_numpy(np.stack([sources, targets])).long(),
        edge_weight=None,
        node_features=torch.from_numpy(node_features.astype(np.float32)),
        active_node_mask=torch.from_numpy(event_counts > 0),
        node_labels=torch.from_numpy(node_labels),
        node_values=None,
    )
