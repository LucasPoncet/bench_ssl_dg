# tests/unit

## Role in the pipeline
Unit tests, one file per module, in folders that mirror `src/dygssl/`:

```
src/dygssl/temporal_split.py          ->  tests/unit/test_temporal_split.py
src/dygssl/datasets/mooc.py           ->  tests/unit/datasets/test_mooc.py
src/dygssl/backbones/delos.py         ->  tests/unit/backbones/test_delos_backbone.py
src/dygssl/ssl_objectives/delos.py    ->  tests/unit/ssl_objectives/test_delos_objective.py
src/dygssl/backbones/stdgl*.py        ->  tests/unit/backbones/test_stdgl_backbone.py
src/dygssl/ssl_objectives/stdgl.py    ->  tests/unit/ssl_objectives/test_stdgl_objective.py
src/dygssl/tasks/node_classification.py -> tests/unit/tasks/test_node_classification.py
src/dygssl/training/pretraining_loop.py -> tests/unit/training/test_pretraining_loop.py
src/dygssl/run_tracking/run_folder.py ->  tests/unit/run_tracking/test_run_folder.py
```

## Contract
None.

## What goes here / what does not
Goes here:
- Fast CPU tests of what is specific to one module (contract tests already cover the Protocol).
- `conftest.py`: fixtures shared by several unit-test files (e.g. `small_delos_backbone`).

Does not go here:
- Contract checks (`contracts/`).

## How to add one
Add `tests/unit/<folder of the module>/test_<module>.py` and use the fixtures of
`tests/conftest.py`. File names must be unique across `tests/` (pytest imports them by base
name, without `__init__.py`), so when two modules share a name, add the folder's kind:
`test_delos_backbone.py`, `test_delos_objective.py`.
