# configs

## Role in the pipeline
Hydra configs (A10). Top-level files compose the groups: `pretrain_ssl.yaml`, `evaluate_embeddings.yaml`, `run_heuristic.yaml`. Groups without a default are marked `???` and must be chosen on the command line. The resolved config is copied into each run folder.

## Contract
None.

## What goes here / what does not
Goes here:
- One folder per config group; one YAML per component.
- `data_root`/`runs_root` read `DATA_ROOT`/`RUNS_ROOT` via `${oc.env:...}`.
- `experiment/`: presets, one per script and experiment, that fill the `???` groups and set
  keys (`# @package _global_`), selected with `+experiment=<name>`. Not a plug-in group.

Does not go here:
- Outputs (Hydra's own output folders are disabled; run folders are written by `run_tracking/`).
- Metrics and diagnostics groups: they are selected by name lists (`metrics`, `diagnostics.names`).

## How to add one
Add a group only together with a new plug-in type (team decision).

Add an experiment preset freely: `configs/experiment/<script>_<experiment>.yaml`. It starts with
`# @package _global_`, picks components with `defaults: - override /<group>: <name>`, then sets
keys. A preset can extend another (`defaults: - /experiment/<other>`). Command-line overrides
written after `+experiment=...` still win.
