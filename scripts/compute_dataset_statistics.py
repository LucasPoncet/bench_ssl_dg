"""Compute the label-dynamics table of every dataset (persistence, switch %, ...)."""


def compute_dataset_statistics() -> None:
    """Compute the label-dynamics table of every dataset (persistence, switch %, ...).

    Raises:
        NotImplementedError: Always, until the script is implemented (task board INF-11).
    """
    raise NotImplementedError(
        "Load each dataset, compute per-dataset statistics (num snapshots, nodes, edges, label "
        "persistence, label-switch percentage, unseen-node percentage) and write one CSV table."
    )


if __name__ == "__main__":
    compute_dataset_statistics()
