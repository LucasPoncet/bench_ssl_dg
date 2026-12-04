"""Parametrise contract tests over the registered names of a registry, or skip if it is empty."""

import pytest

from dygssl.registry import Registry


def registered_names(registry: Registry) -> list:
    """Return the names of `registry`, or one skipped placeholder if the registry is empty.

    Args:
        registry: Registry whose components a contract test runs on.

    Returns:
        A list usable in `pytest.mark.parametrize`.
    """
    if registry.names():
        return registry.names()
    skip_reason = f"No {registry.component_kind} registered yet"
    return [pytest.param(None, marks=pytest.mark.skip(reason=skip_reason))]
