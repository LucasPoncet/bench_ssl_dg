# augmentations

## Role in the pipeline
Stochastic views used inside SSL objectives during pretraining (`training/pretraining_loop.py` → `SSLObjective.compute_loss`).

## Contract
Protocol: `GraphAugmentation` in `protocol.py`; registry: `AUGMENTATION_REGISTRY` in `src/dygssl/registry.py`.

```python
class GraphAugmentation(Protocol):
    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph: ...
```

Invariants:
- Must not modify its input; returns a new `DynamicGraph`.
- Deterministic for a fixed generator state; no global RNG (A.5.3).

Construction rule used by the contract test: `cls()`; other constructor parameters have defaults set in the config.

## What goes here / what does not
Goes here:
- View constructions shared by several methods (edge dropping, feature masking, timespan sampling).

Does not go here:
- Whole-input transforms applied once (`input_transforms/`).

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/augmentations/<name>.py`, named after the component.
3. Implement `GraphAugmentation` and register the class with `@AUGMENTATION_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/augmentations/__init__.py` so that registration runs.
5. Add a config file `configs/augmentation/<name>.yaml`.
6. Run `uv run pytest tests/contracts/test_augmentation_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `activeness_edge_masking` | MaskDGNN (He et al., IJCAI 2025) | masks edges between low-activeness nodes (neighbourhood change + PageRank); used by `mask_dgnn` |
| `edge_dropping` | GRACE (Zhu et al., 2020), Eq. 3 | removes stored directions independently and keeps edge weights aligned |
| `feature_masking` | GRACE (Zhu et al., 2020), Eq. 4 | zeros entire feature columns across all nodes |
