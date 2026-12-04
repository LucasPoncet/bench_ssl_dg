"""Name-to-class registries, one per plug-in type, so that configs select components by name."""

from collections.abc import Callable


class Registry:
    """Maps registry names (snake_case strings) to component classes of one plug-in type.

    Args:
        component_kind: Human-readable kind of component, used in error messages.
    """

    def __init__(self, component_kind: str) -> None:
        """Create an empty registry for components of kind `component_kind`."""
        self.component_kind = component_kind
        self._components: dict[str, type] = {}

    def register(self, name: str) -> Callable[[type], type]:
        """Return a class decorator that registers the decorated class under `name`.

        Args:
            name: Registry name, in snake_case (e.g. "cldg").

        Returns:
            A decorator that registers the class and returns it unchanged.

        Raises:
            ValueError: When the decorator runs, if `name` is already registered.
        """

        def register_component(component: type) -> type:
            if name in self._components:
                raise ValueError(f"{self.component_kind} '{name}' is already registered.")
            self._components[name] = component
            return component

        return register_component

    def get(self, name: str) -> type:
        """Return the class registered under `name`.

        Args:
            name: Registry name.

        Returns:
            The registered class.

        Raises:
            KeyError: If `name` is not registered; the message lists the available names.
        """
        if name not in self._components:
            raise KeyError(
                f"Unknown {self.component_kind} '{name}'. Available: {self.names() or 'none'}."
            )
        return self._components[name]

    def names(self) -> list[str]:
        """Return the registered names, sorted alphabetically."""
        return sorted(self._components)


DATASET_REGISTRY = Registry("dataset")
INPUT_TRANSFORM_REGISTRY = Registry("input transform")
BACKBONE_REGISTRY = Registry("backbone")
AUGMENTATION_REGISTRY = Registry("augmentation")
SSL_OBJECTIVE_REGISTRY = Registry("SSL objective")
TASK_REGISTRY = Registry("downstream task")
READOUT_HEAD_REGISTRY = Registry("readout head")
HEURISTIC_REGISTRY = Registry("heuristic")
METRIC_REGISTRY = Registry("metric")
DIAGNOSTIC_REGISTRY = Registry("representation diagnostic")
