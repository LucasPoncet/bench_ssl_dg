# configs/readout_head

## Role in the pipeline
Hydra config group `readout_head`: one YAML file per component of `READOUT_HEAD_REGISTRY`, selected with `readout_head=<name>` on the command line. Composed by the top-level configs in `configs/`.

## Contract
None.

## What goes here / what does not
Goes here:
- `<name>.yaml` with `name: <registry name>` and the component's constructor arguments.

Does not go here:
- Code or defaults that belong in the component's constructor.

## How to add one
Add `configs/readout_head/<name>.yaml` when you add the component (`docs/contributing.md`, A.4 step 5).
