# slurm

## Role in the pipeline
Plain `sbatch` templates (A13). `single_run.sbatch` runs one script; `array_sweep.sbatch` runs line `$SLURM_ARRAY_TASK_ID` of a sweep file. Both source `cluster_settings/<cluster>.sh`, run `uv sync --extra $UV_TORCH_EXTRA --locked`, then `uv run python ...`.

A sweep file is a text file with one run per line: `<script> <hydra overrides>`, e.g.
`scripts/pretrain_ssl.py dataset=reddit backbone=per_snapshot_gcn ssl_objective=cldg seed=0`.
Create `slurm/logs/` before submitting (`mkdir -p slurm/logs`); it is git-ignored.

## Contract
None.

## What goes here / what does not
Goes here:
- Job templates and per-cluster settings.

Does not go here:
- Experiment logic (scripts) or sweep files with results.

## How to add one
To support a new cluster, copy `cluster_settings/generic.sh` and fill every `TODO_CLUSTER` (`grep -rn TODO_CLUSTER slurm/`).
