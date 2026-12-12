# input_transforms

## Role in the pipeline
`prepare_pretraining_graphs` applies the transform once after splitting the original chronology.
Static views reduce train and validation separately, with no training context in validation.
Temporal controls change only the training graph. Downstream tasks and their encoders always
see the original chronology, never the transformed SSL inputs.

## Contract
Protocol: `InputTransform` in `protocol.py`; registry: `INPUT_TRANSFORM_REGISTRY` in `src/dygssl/registry.py`.

```python
class InputTransform(Protocol):
    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph: ...
```

Invariants:
- Must not modify its input; returns a new `DynamicGraph`.
- The output is a valid `DynamicGraph` over the same global node set.
- Same generator seed, same output; no global RNG (A.5.3).

Construction rule used by the contract test: `cls()`; other constructor parameters have defaults set in the config.

## What goes here / what does not
Goes here:
- Whole-graph rewrites applied once: keep the last snapshot, aggregate, shuffle time, keep a window.

Does not go here:
- Stochastic views inside an SSL objective (those are `augmentations/`).

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/input_transforms/<name>.py`, named after the component.
3. Implement `InputTransform` and register the class with `@INPUT_TRANSFORM_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/input_transforms/__init__.py` so that registration runs.
5. Add a config file `configs/input_transform/<name>.yaml`.
6. Run `uv run pytest tests/contracts/test_input_transform_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `identity` | - | returns the graph unchanged |
| `last_snapshot` | - | keeps only the last snapshot (static baselines) |
| `aggregated_snapshot` | - | merges all snapshots into one (static baselines) |
| `temporal_shuffle` | - | control: destroys temporal order |
| `context_window` | - | keeps the last `k` snapshots |
