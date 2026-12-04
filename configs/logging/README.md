# configs/logging

## Role in the pipeline
Hydra config group `logging`: optional W&B mirroring, off by default and `offline` (A12).

## Contract
None.

## What goes here / what does not
Goes here:
- `default.yaml` and variants (e.g. online W&B on a login node).

Does not go here:
- Run-folder settings (fixed by A.6).

## How to add one
Add a YAML file with the `wandb` keys of `default.yaml`.
