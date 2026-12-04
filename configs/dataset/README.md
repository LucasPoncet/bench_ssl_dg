# configs/dataset

## Role in the pipeline
Hydra config group `dataset`: one YAML file per component of `DATASET_REGISTRY`, selected with `dataset=<name>` on the command line. Composed by the top-level configs in `configs/`.

## Contract
None.

## What goes here / what does not
Goes here:
- `<name>.yaml` with `name: <registry name>` and the component's constructor arguments.

Does not go here:
- Code or defaults that belong in the component's constructor.

## How to add one
Add `configs/dataset/<name>.yaml` when you add the component (`docs/contributing.md`, A.4 step 5).
