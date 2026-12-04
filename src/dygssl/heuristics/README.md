# heuristics

## Role in the pipeline
Label-free or train-label-only baselines that plug in at the "task builds examples" step and skip pretraining. Called by `scripts/run_heuristic.py`.

## Contract
Protocol: `TaskHeuristic` in `protocol.py`; registry: `HEURISTIC_REGISTRY` in `src/dygssl/registry.py`.

```python
class TaskHeuristic(Protocol):
    supported_task: str  # a TASK_REGISTRY name

    def predict(
        self, graph: DynamicGraph, train_examples: TaskExamples, examples: TaskExamples
    ) -> Tensor: ...

    # [num_examples, output_dim]
```

Invariants:
- `supported_task` exists in `TASK_REGISTRY`.
- Output `[num_examples, output_dim]`, same format as a readout head.
- Uses only training labels, never val/test targets.

Construction rule used by the contract test: `cls()`; its task is built with `TASK_REGISTRY.get(supported_task)()`.

## What goes here / what does not
Goes here:
- Simple, non-learned baselines.

Does not go here:
- Anything trained by gradient descent.

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/heuristics/<name>.py`, named after the component.
3. Implement `TaskHeuristic` and register the class with `@HEURISTIC_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/heuristics/__init__.py` so that registration runs.
5. Add a config file `configs/heuristic/<name>.yaml`.
6. Run `uv run pytest tests/contracts/test_heuristic_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `copy_last_label` | - | node classification; the "persistence floor" |
| `edgebank` | EdgeBank. TODO: add citation | link prediction |
| `last_value` | - | forecasting |
