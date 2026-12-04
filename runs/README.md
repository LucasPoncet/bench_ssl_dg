# runs

## Role in the pipeline
Default `RUNS_ROOT`: every training or evaluation script writes exactly one run folder here, never overwriting one. Contents are git-ignored (A11); set `RUNS_ROOT` to scratch on clusters.

```
runs/<experiment_name>/<YYYY-MM-DD_HH-MM-SS>_<dataset>_<backbone>_<ssl_objective>_seed<seed>/
├── config.yaml          # fully resolved Hydra config
├── run_info.json        # git commit, dirty flag, start/end time, duration_seconds,
│                        # hostname, slurm_job_id, python/torch/cuda versions, gpu name
├── metrics.json         # final metrics, per task, per split, per evaluation protocol
├── training_curve.csv   # one row per logged step/epoch (losses + diagnostics)
├── plots/               # PNG figures for this run
└── checkpoints/         # model weights (large; never committed)
```

An evaluation run records the pretraining run it used in `run_info.json`. W&B, when enabled, only mirrors these folders.

## Contract
None.

## What goes here / what does not
Goes here:
- Run folders written by `src/dygssl/run_tracking/run_folder.py`.

Does not go here:
- Anything committed except this README.

## How to add one
Runs are created by the scripts; never by hand.
