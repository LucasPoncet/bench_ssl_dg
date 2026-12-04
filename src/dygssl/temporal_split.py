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

    Args:
        num_snapshots: Number of snapshots of the graph.
        train_fraction: Fraction of snapshots in the training period (the earliest ones).
        val_fraction: Fraction of snapshots in the validation period (the next ones); the
            remaining, latest snapshots form the test period.

    Returns:
        A TemporalSplit whose three periods are disjoint, consecutive and in time order.

    Raises:
        NotImplementedError: Always, until the split is implemented (task board INF-02).
    """
    raise NotImplementedError(
        "Split range(num_snapshots) into three consecutive, non-empty, disjoint periods "
        "(train, then val, then test) from train_fraction and val_fraction; decide the rounding "
        "rule and validate the fractions."
    )
