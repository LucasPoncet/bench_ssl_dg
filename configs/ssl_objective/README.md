# configs/ssl_objective

## Role in the pipeline
Hydra config group `ssl_objective`: one YAML file per component of `SSL_OBJECTIVE_REGISTRY`, selected with `ssl_objective=<name>` on the command line. Composed by the top-level configs in `configs/`.

## Contract
None.

## What goes here / what does not
Goes here:
- `<name>.yaml` with `name: <registry name>` and the component's constructor arguments.

Does not go here:
- Code or defaults that belong in the component's constructor.

## How to add one
Add `configs/ssl_objective/<name>.yaml` when you add the component (`docs/contributing.md`, A.4 step 5).
