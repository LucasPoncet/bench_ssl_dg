# scripts

## Role in the pipeline
Entry points, run as `uv run python scripts/<name>.py`. The Hydra scripts (`pretrain_ssl.py`, `evaluate_embeddings.py`, `run_heuristic.py`) each write exactly one run folder (A.5.4). `check_environment.py` is the only script with a body so far.

## Contract
None.

## What goes here / what does not
Goes here:
- Thin entry points that build components from the registries and call library functions.

Does not go here:
- Library logic (it goes in `src/dygssl/` so that it can be tested).

## How to add one
One script per user-facing action; claim its row on the task board.

## Catalog
| Script | Purpose | Task board |
|---|---|---|
| `check_environment.py` | print Python/torch/CUDA/PyG versions, GPUs, DATA_ROOT, RUNS_ROOT | - |
| `download_datasets.py` | fetch raw dataset files into DATA_ROOT | DAT- |
| `compute_dataset_statistics.py` | label-dynamics table (persistence, switch %, ...) | INF-11 |
| `pretrain_ssl.py` | SSL pretraining, one run folder | INF-03 |
| `evaluate_embeddings.py` | linear probing / fine-tuning / low-label | INF-04 to INF-06 |
| `run_heuristic.py` | heuristic baselines | HEU- |
| `aggregate_results.py` | collect `metrics.json` into one table | INF-09 |
| `make_plots.py` | figures | INF-10 |
