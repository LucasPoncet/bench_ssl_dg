# training

## Role in the pipeline
SSL pretraining (step "SSL pretraining" in `docs/architecture.md`). `pretraining_loop.pretrain_backbone` is called by `scripts/pretrain_ssl.py`: it optimises the backbone and the objective on the training-period graph, logs losses and diagnostics to `training_curve.csv` and saves the checkpoint in the run folder.

## Contract
None.

## What goes here / what does not
Goes here:
- The pretraining loop (plain functions).

Does not go here:
- Method-specific logic (in the SSL objective).
- Downstream evaluation (`evaluation/`).

## How to add one
Extend `pretraining_loop.py`; claim INF-03 on the task board first.
