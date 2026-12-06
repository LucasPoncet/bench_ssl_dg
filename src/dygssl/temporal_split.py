"""Temporal train/validation/test split of the snapshots of a dynamic graph."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TemporalSplit:
    """Which snapshots belong to the training, validation and test periods.

    Attributes:
        train_snapshot_indices: Indices of the training-period snapshots, in time order.
        val_snapshot_indices: Indices of the validation-period snapshots, in time order.
        test_snapshot_indices: Indices of the test-period snapshots, in time order.
    """

    train_snapshot_indices: list[int]
    val_snapshot_indices: list[int]
    test_snapshot_indices: list[int]


def split_snapshots_by_period(
    num_snapshots: int, train_fraction: float, val_fraction: float
) -> TemporalSplit:
    """Split snapshot indices into consecutive training, validation and test periods.

    The training period holds the first `int(num_snapshots * train_fraction)` snapshots and the
    validation period the next `int(num_snapshots * val_fraction)`; each gets at least one
    snapshot. The remaining, latest snapshots form the test period.

    Args:
        num_snapshots: Number of snapshots of the graph.
        train_fraction: Fraction of snapshots in the training period (the earliest ones).
        val_fraction: Fraction of snapshots in the validation period (the next ones).

    Returns:
        A TemporalSplit whose three periods are disjoint, consecutive and in time order.

    Raises:
        ValueError: If the test period would be empty.
    """
    train_end = max(1, int(num_snapshots * train_fraction))
    val_end = train_end + max(1, int(num_snapshots * val_fraction))
    if val_end >= num_snapshots:
        raise ValueError(
            f"No test snapshot left: {num_snapshots} snapshots, train_fraction="
            f"{train_fraction}, val_fraction={val_fraction}."
        )
    return TemporalSplit(
        train_snapshot_indices=list(range(train_end)),
        val_snapshot_indices=list(range(train_end, val_end)),
        test_snapshot_indices=list(range(val_end, num_snapshots)),
    )
