# diagnostics

## Role in the pipeline
Label-free measures of the embeddings, logged by `training/pretraining_loop.py` every `diagnostics.every_n_epochs` epochs into `training_curve.csv`.

## Contract
Protocol: `RepresentationDiagnostic` in `protocol.py`; registry: `DIAGNOSTIC_REGISTRY` in `src/dygssl/registry.py`.

```python
class RepresentationDiagnostic(Protocol):
    def __call__(
        self, backbone: DynamicGraphBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> float: ...
```

Invariants:
- Returns a finite Python `float`.
- Receives the backbone so view-based measures can build views (A20).
- All randomness from `generator`.

Construction rule used by the contract test: `cls()`, paired with every registered backbone.

## What goes here / what does not
Goes here:
- Measures that need no labels.

Does not go here:
- Metrics that need targets (`metrics/`).

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/diagnostics/<name>.py`, named after the component.
3. Implement `RepresentationDiagnostic` and register the class with `@DIAGNOSTIC_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/diagnostics/__init__.py` so that registration runs.
5. No config group: the component is selected by name in a list (`diagnostics.names` in `configs/pretrain_ssl.yaml`).
6. Run `uv run pytest tests/contracts/test_diagnostic_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `rankme` | RankMe, Garrido et al. 2023 | effective rank |
| `lidar` | LiDAR, Thilak et al., ICLR 2024 | view-based |
| `temporal_smoothness` | - | definition to decide: needs team decision |
