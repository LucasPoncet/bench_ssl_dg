# slurm/cluster_settings

## Role in the pipeline
One shell file per cluster, sourced by the sbatch templates: partition, account, QoS, time limit, scratch paths (`UV_CACHE_DIR`, `DATA_ROOT`, `RUNS_ROOT`) and the torch extra. Unknown values are `TODO_CLUSTER` (A14) and must come from each cluster's documentation.

## Contract
None.

## What goes here / what does not
Goes here:
- `ruche.sh`, `inria.sh`, `generic.sh`.

Does not go here:
- `module load cuda` (PyTorch wheels bundle the CUDA runtime).
- Secrets or tokens.

## How to add one
Copy `generic.sh` to `<cluster>.sh`; fill every `TODO_CLUSTER`; add a task-board row.
