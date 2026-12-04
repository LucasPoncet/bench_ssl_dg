# tests/unit

## Role in the pipeline
Unit tests of the core modules: `dynamic_graph.py`, `registry.py`, `temporal_split.py` (skipped until implemented) and `run_tracking/run_folder.py`.

## Contract
None.

## What goes here / what does not
Goes here:
- Fast CPU tests of one module each.

Does not go here:
- Contract checks (`contracts/`).

## How to add one
Add `test_<module>.py`; use the fixtures of `tests/conftest.py`.
