# configs/heuristic

## Role in the pipeline
Hydra config group `heuristic`: one YAML file per component of `HEURISTIC_REGISTRY`, selected with `heuristic=<name>` on the command line. Composed by the top-level configs in `configs/`.

## Contract
None.

## What goes here / what does not
Goes here:
- `<name>.yaml` with `name: <registry name>` and the component's constructor arguments.

Does not go here:
- Code or defaults that belong in the component's constructor.

## How to add one
Add `configs/heuristic/<name>.yaml` when you add the component (`docs/contributing.md`, A.4 step 5).
