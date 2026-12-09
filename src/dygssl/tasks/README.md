# tasks

## Role in the pipeline
Downstream tasks: build labelled examples from the graph and a temporal split, and turn node embeddings into per-example features. Called by `scripts/evaluate_embeddings.py` (with `evaluation/`) and `scripts/run_heuristic.py`. `task_examples.py` holds `TaskExamples` and `TaskSplit`.

## Contract
Protocol: `DownstreamTask` in `protocol.py`; registry: `TASK_REGISTRY` in `src/dygssl/registry.py`.

```python
class DownstreamTask(Protocol):
    name: str
    target_kind: Literal["classification", "regression"]

    def build_split(self, graph, temporal_split, generator) -> TaskSplit: ...
    def output_dim(self, graph) -> int: ...
    def example_features(self, node_embeddings: Tensor, examples: TaskExamples) -> Tensor: ...

    # [num_snapshots, num_nodes, d] -> [num_examples, feature_dim]
```

Invariants:
- `TaskExamples`: `snapshot_indices` long `[n]`, `node_indices` long `[n, 1 or 2]`, `targets` long `[n]` or float `[n, target_dim]`, `subset_masks` bool `[n]` each.
- Train examples only use training-period snapshots (likewise val/test).
- Subsets for subset metrics are declared in `subset_masks` (A21).

Construction rule used by the contract test: `cls()`.

## What goes here / what does not
Goes here:
- One file per task; its example construction, negative sampling and feature combination.

Does not go here:
- Readout heads, metrics, training loops.

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/tasks/<name>.py`, named after the component.
3. Implement `DownstreamTask` and register the class with `@TASK_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/tasks/__init__.py` so that registration runs.
5. Add a config file `configs/task/<name>.yaml`.
6. Run `uv run pytest tests/contracts/test_task_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `node_classification` | - | dynamic: label at `t+1`; subsets `label_switch`, `active_at_t`, `inactive_seen_at_t`, `unseen_node` |
| `link_prediction` | - | will edge `(i, j)` exist at `t+1`; negatives `random | historical | inductive` |
| `forecasting` | - | future `node_values` (datasets to decide) |
