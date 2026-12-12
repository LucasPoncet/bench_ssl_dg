"""Input transforms. Import each transform module here so that it registers."""

from dygssl.input_transforms import (  # noqa: F401
    aggregated_snapshot,
    context_window,
    identity,
    last_snapshot,
    temporal_shuffle,
)
