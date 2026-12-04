# run_tracking

## Role in the pipeline
Writes run folders (`docs/contributing.md`, A.6). `run_folder.py` creates the folder (never overwriting one) and writes `config.yaml`, `run_info.json`, `metrics.json`; `wandb_mirror.py` optionally mirrors a finished folder to W&B. Used by every script that trains or evaluates.

## Contract
None.

## What goes here / what does not
Goes here:
- Run-folder layout and files; the optional W&B mirror.

Does not go here:
- Training curves and plots logic (written by the loop and `scripts/make_plots.py`).

## How to add one
Change the layout only with a team decision: `scripts/aggregate_results.py` depends on it.
