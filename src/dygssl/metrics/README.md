# metrics

## Role in the pipeline
Score predictions against targets in `evaluation/` and `scripts/run_heuristic.py`, overall and on each subset of `TaskExamples.subset_masks`.

## Contract
Protocol: `Metric` in `protocol.py`; registry: `METRIC_REGISTRY` in `src/dygssl/registry.py`.

```python
class Metric(Protocol):
    target_kind: Literal["classification", "regression"]

    def __call__(self, predictions: Tensor, targets: Tensor) -> float: ...
```

Invariants:
- Returns a Python `float`.
- Applied only to tasks of the same `target_kind`.
- Subset metrics = the same metric on a subset mask (A21); e.g. accuracy on label switches.

Construction rule used by the contract test: `cls()`.

## What goes here / what does not
Goes here:
- Pure functions of `(predictions, targets)`.

Does not go here:
- Subset selection (tasks own it).

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/metrics/<name>.py`, named after the component.
3. Implement `Metric` and register the class with `@METRIC_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/metrics/__init__.py` so that registration runs.
5. No config group: the component is selected by name in a list (`metrics: [...]` in `configs/evaluate_embeddings.yaml` and `configs/run_heuristic.yaml`).
6. Run `uv run pytest tests/contracts/test_metric_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `accuracy` | - | classification |
| `macro_f1` | - | classification |
| `auroc` | - | classification |
| `auprc` | - | classification |
| `mae` | - | regression |
| `rmse` | - | regression |
