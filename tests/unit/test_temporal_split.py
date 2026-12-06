"""Unit tests for split_snapshots_by_period."""

import pytest

from dygssl.temporal_split import split_snapshots_by_period


def test_periods_are_consecutive_and_cover_all_snapshots():
    """Train, then val, then test: disjoint, in time order, covering every snapshot."""
    temporal_split = split_snapshots_by_period(10, train_fraction=0.6, val_fraction=0.2)
    all_indices = (
        temporal_split.train_snapshot_indices
        + temporal_split.val_snapshot_indices
        + temporal_split.test_snapshot_indices
    )
    assert all_indices == list(range(10))


def test_every_period_is_non_empty():
    """No period is empty, even for few snapshots."""
    temporal_split = split_snapshots_by_period(3, train_fraction=0.6, val_fraction=0.2)
    assert temporal_split.train_snapshot_indices
    assert temporal_split.val_snapshot_indices
    assert temporal_split.test_snapshot_indices


def test_delos_ratios_on_thirty_snapshots():
    """70 / 10 / 20 on 30 snapshots gives 21 / 3 / 6, as in the DELOS repository."""
    temporal_split = split_snapshots_by_period(30, train_fraction=0.7, val_fraction=0.1)
    assert len(temporal_split.train_snapshot_indices) == 21
    assert len(temporal_split.val_snapshot_indices) == 3
    assert len(temporal_split.test_snapshot_indices) == 6


def test_empty_test_period_is_rejected():
    """Fractions that leave no test snapshot raise ValueError."""
    with pytest.raises(ValueError, match="No test snapshot"):
        split_snapshots_by_period(4, train_fraction=0.75, val_fraction=0.25)
