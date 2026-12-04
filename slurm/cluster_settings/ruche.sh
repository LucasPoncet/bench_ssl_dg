#!/usr/bin/env bash
# Cluster settings for Ruche (Mésocentre Paris-Saclay). Sourced by slurm/*.sbatch.
# Every TODO_CLUSTER value is unknown (assumption A14): fill it in from the cluster's documentation.

# Slurm options, passed on the command line:  sbatch $SLURM_SBATCH_OPTIONS slurm/single_run.sbatch ...
export SLURM_PARTITION="TODO_CLUSTER"      # GPU partition name
export SLURM_ACCOUNT="TODO_CLUSTER"        # project account; leave empty if not required
export SLURM_QOS="TODO_CLUSTER"            # quality of service; leave empty if not required
export SLURM_TIME_LIMIT="TODO_CLUSTER"     # e.g. 04:00:00, within the partition's maximum
export SLURM_GPUS_PER_JOB="1"

# Storage: keep the uv cache, data and runs on scratch to avoid home quotas.
export SCRATCH_ROOT="TODO_CLUSTER"         # e.g. the cluster's per-user scratch directory
export UV_CACHE_DIR="${SCRATCH_ROOT}/uv_cache"
export DATA_ROOT="${SCRATCH_ROOT}/dygssl/data"
export RUNS_ROOT="${SCRATCH_ROOT}/dygssl/runs"

# PyTorch wheels bundle the CUDA runtime: do NOT `module load cuda`.
# Extra matching the nodes' driver (see README, "Choosing the CUDA build").
export UV_TORCH_EXTRA="TODO_CLUSTER"       # cu126 or cu128

# Compute nodes often have no internet access (assumption A12).
export WANDB_MODE="offline"
