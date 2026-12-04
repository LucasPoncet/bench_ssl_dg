#!/usr/bin/env bash
# One run of one script. Usage (from the repository root):
#   source slurm/cluster_settings/<cluster>.sh
#   sbatch --partition="$SLURM_PARTITION" --account="$SLURM_ACCOUNT" --qos="$SLURM_QOS" \
#          --time="$SLURM_TIME_LIMIT" --gpus="$SLURM_GPUS_PER_JOB" \
#          slurm/single_run.sbatch <cluster> scripts/pretrain_ssl.py dataset=reddit ...
#SBATCH --job-name=dygssl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/logs/%x_%j.out

set -euo pipefail

cluster_name="$1"
shift
source "slurm/cluster_settings/${cluster_name}.sh"

uv sync --extra "${UV_TORCH_EXTRA}" --locked
uv run python "$@"
