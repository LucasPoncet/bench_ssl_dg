# dygssl

## Role in the pipeline
The Python package. Core modules: `dynamic_graph.py` (data containers), `temporal_split.py`, `registry.py` (the ten registries), `seeding.py`. One folder per plug-in type (see `docs/architecture.md`) plus `training/`, `evaluation/`, `run_tracking/`.

## Contract
None.

## What goes here / what does not
Goes here:
- Library code imported by `scripts/`.

Does not go here:
- Entry points (`scripts/`), configs (`configs/`), outputs (`runs/`).

## How to add one
Add a component in its plug-in folder (see that folder's README). A new plug-in type or top-level module needs a team decision.
