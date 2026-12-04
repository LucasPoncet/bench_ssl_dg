# evaluation

## Role in the pipeline
The three evaluation protocols (A9), called by `scripts/evaluate_embeddings.py` according to `evaluation.protocol` and `evaluation.label_fraction`: `linear_probing.py` (frozen backbone + readout head), `fine_tuning.py` (backbone + head trained together), `label_subsampling.py` (keep a fraction of training examples for the low-label regime).

## Contract
None.

## What goes here / what does not
Goes here:
- Protocol functions: fit on train examples only, select on val only, score val and test overall and per subset.

Does not go here:
- Metrics (`metrics/`), heads (`readout_heads/`), task logic (`tasks/`).

## How to add one
The protocols are plain functions, not plug-ins (A9). Adding one is a team decision.
