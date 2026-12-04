# configs/split

## Role in the pipeline
Hydra config group `split`: how snapshots are split into training, validation and test periods (`temporal_split.split_snapshots_by_period`). Also used for transfer across time (evaluate on later snapshots than those used for pretraining).

## Contract
None.

## What goes here / what does not
Goes here:
- One YAML per split scheme (e.g. fractions of snapshots).

Does not go here:
- Task-specific example construction (`tasks/`).

## How to add one
Add a YAML file once `split_snapshots_by_period` is implemented (INF-02); its keys are its arguments.
