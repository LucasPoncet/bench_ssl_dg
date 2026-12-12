# backbones

## Role in the pipeline
Encoders that map a dynamic graph to node embeddings at every time step. Trained by the SSL objective in `training/pretraining_loop.py`, then frozen (linear probing) or fine-tuned in `evaluation/`.

## Contract
Protocol: `DynamicGraphBackbone` in `protocol.py`; registry: `BACKBONE_REGISTRY` in `src/dygssl/registry.py`.

```python
class DynamicGraphBackbone(Protocol):  # implementations subclass torch.nn.Module
    embedding_dim: int

    def forward(self, graph: DynamicGraph) -> Tensor: ...

    # returns float [num_snapshots, num_nodes, embedding_dim]
```

Invariants:
- Output shape `[num_snapshots, num_nodes, embedding_dim]`, finite values.
- **Causality**: row `t` depends only on snapshots `<= t` (A.5.1); the contract test changes later snapshots and checks earlier rows.
- Full-batch over all snapshots (A8).

Construction rule used by the contract test: `cls(num_features=graph.num_features)`; other parameters (e.g. `embedding_dim`) have defaults.

## What goes here / what does not
Goes here:
- Encoders, including the native encoder of a method's paper (registered here, A18).

Does not go here:
- Projection heads, predictors, target encoders (they belong to the SSL objective).
- Task readouts (`readout_heads/`).

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/backbones/<name>.py`, named after the component.
3. Implement `DynamicGraphBackbone` and register the class with `@BACKBONE_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/backbones/__init__.py` so that registration runs.
5. Add a config file `configs/backbone/<name>.yaml`.
6. Run `uv run pytest tests/contracts/test_backbone_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `feature_only_mlp` | - | ignores edges |
| `per_snapshot_gcn` | - | static GNN applied to each snapshot independently |
| `grace` | GRACE (Zhu et al., 2020) | independent two-layer GCN per snapshot, hidden width `2 * embedding_dim`, shared ReLU or PReLU after both layers |
| `delos` | DELOS (OPIS team, in preparation) | inner encoder + DELOS predictor; `output: forecast` (t+1) or `encoder` |
| `stdgl` | STDGL (Liu et al., WSDM 2024) | shift + consistency temporal-aware encoders (local GCN recurrence + global edge convolution); `output: shift` (STDGL-s), `consistency` or `both` |
| `mask_dgnn` | MaskDGNN (He et al., IJCAI 2025) | 2-layer linear GCN per snapshot + frequency-enhancing layer (FFT filter over the last `window_size` snapshots) |
| `cldg_plus_plus` | CLDG++ (Xu et al., Neural Networks 2026) | two `per_snapshot_gcn` encoders with separate weights (local, global); outputs the local embeddings; `encode_global` is used by the `cldg_plus_plus` objective |
| `dgcn` | DGCN (Gao et al., IEEE TCYB 2023) | one GCN layer per snapshot over the adjacency + new Dice similarity (`dice_weight`); its weight is evolved over time by a matrix LSTM, trained end to end; snapshot k of the input uses W^(k+1), so give it graphs that start at snapshot 0 (one-snapshot views, as in `cldg`, only train W^1); `encode_with_same_edges` is used by the `dgcn` objective |
| `(to decide)` | - | dynamic backbone(s) shared across methods: needs team decision |
