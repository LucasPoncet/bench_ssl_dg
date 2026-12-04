# datasets

## Role in the pipeline
Loads one dynamic graph, the first step of the pipeline in `docs/architecture.md`. Called by `scripts/pretrain_ssl.py`, `scripts/run_heuristic.py`, `scripts/compute_dataset_statistics.py` (and `scripts/download_datasets.py` fetches the raw files).

## Contract
Protocol: `DynamicGraphDataset` in `protocol.py`; registry: `DATASET_REGISTRY` in `src/dygssl/registry.py`.

```python
class DynamicGraphDataset(Protocol):
    name: str

    def load(self, data_root: Path) -> DynamicGraph: ...
```

Invariants:
- `load` returns a valid `DynamicGraph` (its `__post_init__` validation passes).
- Fixed global node set; nodes absent at a time step have `active_node_mask` False (A6).
- Node labels are long `[num_nodes]` per snapshot, `-1` = no label at this time step.
- Files are read from `data_root/<name>/` (`DATA_ROOT`); a missing folder raises `FileNotFoundError`.

Construction rule used by the contract test: `cls()`; the test skips a dataset whose files raise `FileNotFoundError`.

## What goes here / what does not
Goes here:
- One file per dataset (`reddit.py`, ...) that turns raw files into a `DynamicGraph`.
- The synthetic generator, in `synthetic/`.

Does not go here:
- Downloading (goes in `scripts/download_datasets.py`).
- Temporal splits, input transforms, task examples.

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/datasets/<name>.py`, named after the component.
3. Implement `DynamicGraphDataset` and register the class with `@DATASET_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/datasets/__init__.py` so that registration runs.
5. Add a config file `configs/dataset/<name>.yaml`.
6. Run `uv run pytest tests/contracts/test_dataset_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `reddit` | TODO: add citation | label: user banned (state); 30 snapshots |
| `wikipedia` | TODO: add citation | label: user banned (state); 30 snapshots |
| `mooc` | TODO: add citation | label: student dropout (state); 30 snapshots |
| `nyc_taxi` | TODO: add citation | label: zone congested; hourly |
| `bts_flights` | TODO: add citation | label: airport delayed; daily |
| `music` | TODO: add citation | label: dominant genre (5 classes); monthly |
| `dblp_s` | TODO: add citation | label: research area; yearly |
| `gossipcop` | TODO: add citation | label: fake-news reader; weekly |
| `synthetic` | this benchmark | controlled generator (`synthetic/`); parameters varied one at a time |
| `(to decide)` | - | datasets for spatiotemporal forecasting: needs team decision |
