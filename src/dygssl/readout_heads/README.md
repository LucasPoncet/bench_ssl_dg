# readout_heads

## Role in the pipeline
Small trainable heads on top of example features, fitted by `evaluation/linear_probing.py` or `evaluation/fine_tuning.py`.

## Contract
Protocol: `ReadoutHead` in `protocol.py`; registry: `READOUT_HEAD_REGISTRY` in `src/dygssl/registry.py`.

```python
class ReadoutHead(Protocol):  # implementations subclass torch.nn.Module
    def __init__(self, input_dim: int, output_dim: int) -> None: ...
    def forward(self, example_features: Tensor) -> Tensor: ...

    # [num_examples, input_dim] -> [num_examples, output_dim]
```

Invariants:
- Output shape `[num_examples, output_dim]` (logits or predicted values).
- Fitted on training examples only (A.5.2).

Construction rule used by the contract test: `cls(input_dim=..., output_dim=...)`, as in the Protocol.

## What goes here / what does not
Goes here:
- Heads only.

Does not go here:
- Training loops (`evaluation/`).

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/readout_heads/<name>.py`, named after the component.
3. Implement `ReadoutHead` and register the class with `@READOUT_HEAD_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/readout_heads/__init__.py` so that registration runs.
5. Add a config file `configs/readout_head/<name>.yaml`.
6. Run `uv run pytest tests/contracts/test_readout_head_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `linear` | - | single linear layer |
| `mlp` | - | small MLP |
