"""Collect metrics.json across runs/ into one results table."""


def aggregate_results() -> None:
    """Collect metrics.json across runs/ into one results table.

    Raises:
        NotImplementedError: Always, until the script is implemented (task board INF-09).
    """
    raise NotImplementedError(
        "Walk RUNS_ROOT, read each run's config.yaml and metrics.json, and write one long-format "
        "CSV (one row per run, task, split, protocol, metric)."
    )


if __name__ == "__main__":
    aggregate_results()
