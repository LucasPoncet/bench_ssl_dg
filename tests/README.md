# tests

## Role in the pipeline
Pytest suite, run by CI on Linux and Windows (`uv run pytest`). `conftest.py` holds a real tiny graph (4 snapshots, 6 nodes, 4 features, 2 classes, labels, values, node 5 inactive at `t = 0`, a label switch of node 0 at `t = 2`), its temporal split and a seeded generator.

## Contract
None.

## What goes here / what does not
Goes here:
- `contracts/`: one test file per plug-in type.
- `unit/`: tests of core modules.

Does not go here:
- Tests needing real datasets or GPUs.

## How to add one
Add unit tests next to the module they test (`unit/test_<module>.py`).
