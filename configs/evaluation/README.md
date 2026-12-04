# configs/evaluation

## Role in the pipeline
Hydra config group `evaluation`: `protocol` (`linear_probing` | `fine_tuning`) and `label_fraction` (< 1 for the low-label regime). Read by `scripts/evaluate_embeddings.py`.

## Contract
None.

## What goes here / what does not
Goes here:
- `default.yaml` and named variants (e.g. a low-label preset).

Does not go here:
- Readout-head or task settings (their own groups).

## How to add one
Add a YAML file with the same keys; select it with `evaluation=<name>`.
