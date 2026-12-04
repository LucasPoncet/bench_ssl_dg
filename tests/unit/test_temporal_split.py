"""Unit tests for split_snapshots_by_period (skipped until it is implemented, INF-02)."""

import pytest

from dygssl.temporal_split import split_snapshots_by_period

pytestmark = pytest.mark.skip(reason="split_snapshots_by_period is not implemented yet (INF-02)")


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
