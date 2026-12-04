"""Unit tests for Registry and the ten registry instances."""

import pytest

from dygssl import registry as registry_module
from dygssl.registry import Registry

REGISTRY_INSTANCE_NAMES = [
    "DATASET_REGISTRY",
    "INPUT_TRANSFORM_REGISTRY",
    "BACKBONE_REGISTRY",
    "AUGMENTATION_REGISTRY",
    "SSL_OBJECTIVE_REGISTRY",
    "TASK_REGISTRY",
    "READOUT_HEAD_REGISTRY",
    "HEURISTIC_REGISTRY",
    "METRIC_REGISTRY",
    "DIAGNOSTIC_REGISTRY",
]


def test_register_and_get():
    """A registered class is returned unchanged by the decorator and by get()."""
    example_registry = Registry("example")

    @example_registry.register("first_component")
    class FirstComponent:
        pass

    assert example_registry.get("first_component") is FirstComponent
    assert example_registry.names() == ["first_component"]


def test_duplicate_name_is_rejected():
    """Registering the same name twice raises ValueError."""
    example_registry = Registry("example")
    example_registry.register("duplicated")(type("FirstClass", (), {}))
    with pytest.raises(ValueError, match="already registered"):
        example_registry.register("duplicated")(type("SecondClass", (), {}))


def test_unknown_name_lists_available_names():
    """get() on an unknown name raises KeyError listing the available names."""
    example_registry = Registry("example")
    example_registry.register("available_component")(type("AvailableClass", (), {}))
    with pytest.raises(KeyError, match="available_component"):
        example_registry.get("missing_component")


@pytest.mark.parametrize("registry_name", REGISTRY_INSTANCE_NAMES)
def test_ten_registries_exist(registry_name):
    """Each of the ten plug-in registries is a Registry instance."""
    assert isinstance(getattr(registry_module, registry_name), Registry)
