#!/usr/bin/env bash
# Slurm job array: task i runs line i (1-based) of a sweep file.
# Each line of the sweep file is "<script> <hydra overrides...>", e.g.
#   scripts/pretrain_ssl.py dataset=reddit backbone=per_snapshot_gcn ssl_objective=cldg seed=0
# Usage (from the repository root):
#   source slurm/cluster_settings/<cluster>.sh
#   sbatch --array=1-$(wc -l < <sweep_file>.txt) --partition="$SLURM_PARTITION" \
#          --account="$SLURM_ACCOUNT" --qos="$SLURM_QOS" --time="$SLURM_TIME_LIMIT" \
#          --gpus="$SLURM_GPUS_PER_JOB" slurm/array_sweep.sbatch <cluster> <sweep_file>.txt
#SBATCH --job-name=dygssl_sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=slurm/logs/%x_%A_%a.out

set -euo pipefail

cluster_name="$1"
sweep_file="$2"
source "slurm/cluster_settings/${cluster_name}.sh"

sweep_line="$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${sweep_file}")"
if [[ -z "${sweep_line}" ]]; then
  echo "No line ${SLURM_ARRAY_TASK_ID} in ${sweep_file}" >&2
  exit 1
fi

uv sync --extra "${UV_TORCH_EXTRA}" --locked
# shellcheck disable=SC2086  # the line is intentionally split into script + overrides
uv run python ${sweep_line}
