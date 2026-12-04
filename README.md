# DyGSSL-Bench

DyGSSL-Bench is a benchmark of self-supervised learning (SSL) methods on discrete-time dynamic
graphs (CentraleSupélec / Inria OPIS). Each method pretrains an encoder without labels on the
training period of a dynamic graph; the resulting node embeddings are then evaluated, frozen or
fine-tuned and with full or reduced labels, on dynamic node classification, temporal link
prediction and spatiotemporal forecasting, all under one shared protocol. Heuristic baselines and
label-free representation diagnostics are run alongside.

> Status: skeleton only. Protocols, registries, contract tests and run folders exist; every method,
> dataset, task and training loop is a stub. See [docs/task_board.md](docs/task_board.md).

## Layout

```
├── CLAUDE.md               instructions for Claude Code (imports the two docs below)
├── docs/                   architecture (how it works), contributing (how we work), task board
├── src/dygssl/             the package
│   ├── dynamic_graph.py    GraphSnapshot, DynamicGraph
│   ├── temporal_split.py   TemporalSplit, split_snapshots_by_period
│   ├── registry.py         Registry + the ten plug-in registries
│   ├── seeding.py          set_global_seed
│   ├── datasets/           plug-in: real datasets; synthetic/ holds the controlled generator
│   ├── input_transforms/   plug-in: whole-input transforms (last snapshot, shuffle, ...)
│   ├── backbones/          plug-in: encoders, output [T, N, d], causal
│   ├── augmentations/      plug-in: stochastic views used by SSL objectives
│   ├── ssl_objectives/     plug-in: the benchmarked SSL methods
│   ├── tasks/              plug-in: downstream tasks; TaskExamples, TaskSplit
│   ├── readout_heads/      plug-in: linear / MLP heads
│   ├── heuristics/         plug-in: non-learned baselines
│   ├── metrics/            plug-in: classification and regression metrics
│   ├── diagnostics/        plug-in: label-free embedding diagnostics
│   ├── training/           SSL pretraining loop
│   ├── evaluation/         linear probing, fine-tuning, label subsampling
│   └── run_tracking/       run folders, optional W&B mirror
├── configs/                Hydra configs, one group per configurable plug-in type
├── scripts/                entry points (pretrain, evaluate, heuristics, aggregate, plots, ...)
├── slurm/                  sbatch templates and per-cluster settings (TODO_CLUSTER placeholders)
├── tests/                  tiny-graph fixture, contract tests per plug-in type, unit tests
├── runs/                   run folders (git-ignored; RUNS_ROOT)
└── data/                   datasets (git-ignored; DATA_ROOT)
```

## Setup

Install [uv](https://docs.astral.sh/uv/), then choose **one** PyTorch build (`cpu`, `cu126` or `cu128`, see below).

Linux / macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra cpu            # or --extra cu126 / --extra cu128
uv run pre-commit install
uv run python scripts/check_environment.py
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
uv sync --extra cpu            # or --extra cu126 / --extra cu128
uv run pre-commit install
uv run python scripts/check_environment.py
```

Copy `.env.example` to `.env` to set `DATA_ROOT`, `RUNS_ROOT` and W&B settings. Run everything
through `uv run …`.

### Choosing the CUDA build

Pick the extra whose CUDA version is **≤ the "CUDA Version" printed by `nvidia-smi`**. PyTorch
wheels bundle the CUDA runtime: only the NVIDIA driver is needed (no `module load cuda`).
`torch` is pinned to 2.11.0, the newest version with all three builds on Linux and Windows.

| Extra | Minimum driver CUDA version | Typical hardware |
|---|---|---|
| `cpu` | none | laptops without NVIDIA GPU, CI |
| `cu126` | 12.6 | cluster nodes with older 12.x drivers (V100, A100, RTX 30xx/40xx) |
| `cu128` | 12.8 | RTX 50xx (Blackwell, required), recent drivers (A100, H100, L40S) |

Drivers that only support CUDA 11.x are not supported (A3).

## Running on Slurm

1. Fill every placeholder of your cluster: `grep -rn TODO_CLUSTER slurm/`.
2. Keep caches and outputs on scratch: the cluster settings set `UV_CACHE_DIR`, `DATA_ROOT` and
   `RUNS_ROOT` under `SCRATCH_ROOT`, so that uv's cache does not fill the home quota.
3. Submit from the repository root:

```bash
mkdir -p slurm/logs
source slurm/cluster_settings/ruche.sh
sbatch --partition="$SLURM_PARTITION" --account="$SLURM_ACCOUNT" --qos="$SLURM_QOS" \
       --time="$SLURM_TIME_LIMIT" --gpus="$SLURM_GPUS_PER_JOB" \
       slurm/single_run.sbatch ruche scripts/pretrain_ssl.py dataset=reddit ...
```

Sweeps use `slurm/array_sweep.sbatch` with a text file of one `<script> <overrides>` per line;
see [slurm/README.md](slurm/README.md).

## Documentation

- [docs/architecture.md](docs/architecture.md): how it works.
- [docs/contributing.md](docs/contributing.md): how we work (naming, docstrings, plug-ins, git).
- [docs/task_board.md](docs/task_board.md): who does what.
