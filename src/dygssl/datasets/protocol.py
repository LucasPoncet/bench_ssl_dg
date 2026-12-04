"""Protocol that every dataset (real or synthetic) must satisfy."""

from pathlib import Path
from typing import Protocol

from dygssl.dynamic_graph import DynamicGraph


class DynamicGraphDataset(Protocol):
    """Loads one dynamic graph from disk (or generates it, for synthetic datasets).

    Invariants:
        - `load` returns a valid DynamicGraph: its `__post_init__` validation passes.
        - Node labels are long [num_nodes] per snapshot, -1 meaning "no label at this step".
        - Nodes that do not exist at a time step have `active_node_mask` False.

    Attributes:
        name: The dataset's registry name.
    """

    name: str

    def load(self, data_root: Path) -> DynamicGraph:
        """Load the dataset.

        Args:
            data_root: Root data folder (DATA_ROOT); the dataset reads its own subfolder.

        Returns:
            The dynamic graph.
        """
        ...
