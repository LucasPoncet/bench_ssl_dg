# Instructions for Claude Code — scaffold the DyGSSL-Bench repository

You are setting up the **skeleton** of a research repository: **DyGSSL-Bench**, a benchmark of self-supervised learning (SSL) methods on **dynamic graphs** (CentraleSupélec / Inria OPIS). Four people will work in it in parallel, so clarity matters more than cleverness.

This file has four parts:

- **Part A — Permanent conventions.** These become `docs/contributing.md`. `CLAUDE.md` imports that file, so every later Claude Code session follows the conventions.
- **Part B — One-time scaffold task.** What to create now.
- **Part C — Assumptions.** Every decision made on our behalf, numbered `A1`, `A2`, and so on. You may not silently change one.
- **Part D — Project context.** The facts you need to write the READMEs and the task board: methods, datasets, tasks, evaluation tracks.

## How to proceed

1. Read this whole file before writing anything.
2. If something is ambiguous or contradicts itself, **stop and ask** before writing code. Do not guess.
3. Do the steps in Part B in order, and commit after each step (see A.7).
4. When you finish, report three things: (a) the acceptance checks you ran and their output, (b) any assumption from Part C that you could not verify or had to change, and (c) anything you were unsure about.
5. **Scaffold only.** Do not implement any SSL method, backbone, dataset loader, task, heuristic, metric, diagnostic or training loop. Bodies that need real logic contain a docstring plus `raise NotImplementedError("…what goes here…")`. There is no smoke test in this pass.

---

# Part A — Permanent conventions (becomes `docs/contributing.md`)

## A.1 Guiding principle: simplest code that is still modular

- Write the simplest code that works. No speculative features, no options nobody asked for, and no "future-proof" layers.
- Modularity exists **only at the plug-in points** listed in A.4. Everything else is plain functions.
- Before you create an abstraction, there must be at least two real uses of it. One use means a function.
- Prefer functions to classes. Use a class only for state (e.g. an `nn.Module`) or for a plug-in that satisfies a Protocol.
- Use no inheritance hierarchies beyond `torch.nn.Module`. Use no metaclasses, no magic, and no dynamic attribute tricks.
- One file has one clear responsibility. A file that needs "and" in its description should be split.
- Keep functions short (as a guideline, under about 40 lines). Do not write deep nesting, and prefer early returns.

## A.2 Naming

Follow PEP 8 strictly:

| Kind | Convention | Example |
|---|---|---|
| Modules, files, folders | `snake_case` | `temporal_shuffle.py` |
| Functions, methods, variables | `snake_case` | `compute_macro_f1`, `num_snapshots` |
| Classes, Protocols, dataclasses | `PascalCase` | `DynamicGraph`, `SSLObjective` |
| Constants | `UPPER_SNAKE_CASE` | `DEFAULT_EMBEDDING_DIM` |
| Config keys (YAML) | `snake_case` | `learning_rate` |
| Registry names (strings) | `snake_case` | `"cldg"`, `"copy_last_label"` |

Rules:

- **A name says what the thing is or does**, so that a new team member understands it without opening the file: `split_snapshots_by_period`, not `process`; `node_embeddings`, not `out`.
- **Banned generic names:** `utils.py`, `helpers.py`, `misc.py`, `common.py`, `tools.py`, `stuff`, `manager`, `handler`, `data2`, `tmp`, `res`, `obj`, `foo`, single letters. One exception: a generic name is allowed when its folder makes the meaning obvious. For example, `protocol.py` inside `backbones/` is fine.
- Accepted domain abbreviations: `ssl`, `gnn`, `gcn`, `mlp`, `num_`, `idx`, `dim`, `config`, plus PyG's `edge_index` because it is universal. Anything else is spelled out.
- Booleans read as questions: `is_inductive`, `has_labels`.
- Tensor variables say what they hold, not their type: `node_features`, not `x_tensor`.
- Each method file is named after the method in lowercase snake case (`cldg.py`, `ddgcl.py`, `mask_dgnn.py`, `dyg_wm.py`).

## A.3 Docstrings and comments

- Use **Google-style docstrings** on every public module, class and function.
- Every docstring that takes or returns a tensor **states its shape and dtype**, e.g. `node_features: Float tensor of shape [num_nodes, num_features].`
- Sections, in this order: one-line summary, optional paragraph, `Args:`, `Returns:`, `Raises:`.
- Prefer docstrings to inline comments. Write an inline comment only to explain a non-obvious *why*, never to restate *what* the code does.
- Each module starts with a docstring of one or two lines saying what belongs in the file.

## A.4 Plug-in points: Protocol, registry, contract test

A **plug-in point** is a place where the benchmark compares interchangeable components. Each plug-in point has three things:

1. **A Protocol** (`protocol.py` in its folder): a `typing.Protocol` stating the exact method signatures, tensor shapes and invariants. It is the *contract*.
2. **A registry**: a name → class mapping, so that configs select components by name (`ssl_objective: cldg`).
3. **A contract test** (`tests/contracts/test_<type>_contract.py`): it runs automatically on *every* registered component and checks the contract on a tiny graph. A component that fails its contract test is not merged.

There are exactly ten plug-in types. Each has its own top-level folder in `src/dygssl/`:

| Plug-in type | Folder | Protocol | Registry |
|---|---|---|---|
| Dataset (real or synthetic) | `datasets/` | `DynamicGraphDataset` | `DATASET_REGISTRY` |
| Input transform | `input_transforms/` | `InputTransform` | `INPUT_TRANSFORM_REGISTRY` |
| Backbone (encoder) | `backbones/` | `DynamicGraphBackbone` | `BACKBONE_REGISTRY` |
| Augmentation (SSL view) | `augmentations/` | `GraphAugmentation` | `AUGMENTATION_REGISTRY` |
| SSL objective (method) | `ssl_objectives/` | `SSLObjective` | `SSL_OBJECTIVE_REGISTRY` |
| Downstream task | `tasks/` | `DownstreamTask` | `TASK_REGISTRY` |
| Readout head | `readout_heads/` | `ReadoutHead` | `READOUT_HEAD_REGISTRY` |
| Heuristic baseline | `heuristics/` | `TaskHeuristic` | `HEURISTIC_REGISTRY` |
| Metric | `metrics/` | `Metric` | `METRIC_REGISTRY` |
| Representation diagnostic | `diagnostics/` | `RepresentationDiagnostic` | `DIAGNOSTIC_REGISTRY` |

To add a new component of one of these types:

1. Claim it in `docs/task_board.md` (see A.8).
2. Create **one file** in the matching folder, named after the component.
3. Implement the Protocol, and register it with the decorator, e.g. `@SSL_OBJECTIVE_REGISTRY.register("cldg")`.
4. Import the module in the folder's `__init__.py` so that registration runs.
5. Add a config file `configs/<group>/<name>.yaml`.
6. Run `uv run pytest tests/contracts`. The contract tests pick up your component automatically.
7. Update the component's row in `docs/task_board.md`.

Add a new plug-in type (an eleventh row) only after the team agrees to it in a PR. Changing an existing Protocol is a team decision too, because it breaks every component of that type.

## A.5 Pipeline invariants (never break these)

1. **Causality.** The embeddings at snapshot `t` depend only on snapshots `≤ t`. The backbone contract test checks this.
2. **No leakage.** SSL pretraining sees only the snapshots of the training period. Readout heads are fitted on training examples only, and model selection uses validation examples only.
3. **Explicit randomness.** All randomness inside augmentations, objectives, tasks and heuristics comes from the `torch.Generator` passed in. Nothing uses the global RNG.
4. **One run, one folder.** Every script that trains or evaluates writes exactly one run folder (A.6) and never overwrites an existing one.

## A.6 Run folders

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

- The root is `${oc.env:RUNS_ROOT,runs}` so that runs can go to cluster scratch.
- Weights & Biases is **optional** and off by default. When on, it mirrors what is in the run folder, and the run folder is the source of truth.
- An evaluation run records the path of the pretraining run it used in its `run_info.json`.

## A.7 Git workflow (4 people)

- `main` is protected: no direct pushes.
- Branch names follow `<firstname>/<short-topic>`, e.g. `lucas/cldg-objective`.
- Each pull request does one logical change, needs at least 1 approving review, and passes CI (ruff + pytest on Linux and Windows, CPU). Merge with a squash merge.
- Commit messages are in the imperative and say what and why: `Add CLDG objective (temporal-view contrastive)`.
- `pre-commit` runs `ruff check --fix` and `ruff format` before every commit.
- Never commit `runs/`, `data/`, checkpoints, `.env`, W&B folders, or notebook outputs.

### Review checklist (the reviewer ticks it in the PR)

- [ ] The contract tests pass, and the component appears in them (not skipped).
- [ ] Names follow A.2; docstrings follow A.3, with shapes.
- [ ] No pipeline invariant from A.5 is broken.
- [ ] A method implementation cites its paper and links the reference code it followed (if any) in its module docstring.
- [ ] Any deviation from the paper is listed under `Deviations from the paper:` in the module docstring.
- [ ] `docs/task_board.md` is updated.

## A.8 Task board

`docs/task_board.md` is the single place that says who does what.

- Claim an item by putting your initials in its `Owner` column and setting `Status` to `in progress`. Do this in a small PR that touches only the task board, so that two people never claim the same item.
- Status values: `todo` → `in progress` → `in review` → `done`. Use `blocked` with a note when needed.
- One owner per item. To hand an item over, edit the row.
- Add new items at the bottom of their section with the next free ID.

## A.9 Environment

- uv manages everything. Run all commands through `uv run …`.
- The PyTorch build is chosen with **one extra**: `uv sync --extra cpu | cu126 | cu128`. Exactly one of these extras may be active at a time.
- On a GPU machine, pick the extra whose CUDA version is **≤ the "CUDA Version" printed by `nvidia-smi`**. RTX 50xx (Blackwell) GPUs need `cu128`.
- PyTorch wheels bundle the CUDA runtime, so on clusters you need only the NVIDIA driver. **Do not `module load cuda`** for PyTorch.

---

# Part B — One-time scaffold task

## B.1 Target tree

Create exactly this tree. Every folder gets a `README.md` that follows the template in B.4.

```
dygssl-bench/
├── CLAUDE.md                      # see B.5
├── README.md                      # see B.7
├── pyproject.toml                 # see B.2
├── uv.lock
├── .python-version                # 3.11
├── .gitignore
├── .env.example                   # DATA_ROOT, RUNS_ROOT, WANDB_PROJECT, WANDB_ENTITY, UV_CACHE_DIR
├── .pre-commit-config.yaml
├── .github/
│   ├── workflows/tests.yml        # ruff + pytest, CPU, ubuntu-latest and windows-latest
│   └── pull_request_template.md   # the review checklist of A.7
│
├── docs/
│   ├── architecture.md            # global logic (B.6)
│   ├── contributing.md            # Part A of this file, verbatim
│   └── task_board.md              # who does what (B.8)
│
├── src/dygssl/
│   ├── __init__.py
│   ├── registry.py                # generic Registry class + the 10 registry instances
│   ├── seeding.py                 # set_global_seed(seed)
│   ├── dynamic_graph.py           # GraphSnapshot, DynamicGraph (B.3)
│   ├── temporal_split.py          # TemporalSplit + split_snapshots_by_period (stub)
│   ├── datasets/                  # protocol.py; one file per dataset
│   │   └── synthetic/             # README only: the controlled generator; it registers as a dataset
│   ├── input_transforms/          # protocol.py
│   ├── backbones/                 # protocol.py
│   ├── augmentations/             # protocol.py
│   ├── ssl_objectives/            # protocol.py (includes SSLMethodTaxonomy)
│   ├── tasks/                     # protocol.py, task_examples.py (TaskExamples, TaskSplit)
│   ├── readout_heads/             # protocol.py
│   ├── heuristics/                # protocol.py
│   ├── metrics/                   # protocol.py
│   ├── diagnostics/               # protocol.py
│   ├── training/
│   │   └── pretraining_loop.py    # stub: pretrain_backbone(...)
│   ├── evaluation/
│   │   ├── linear_probing.py      # stub: frozen backbone + readout head
│   │   ├── fine_tuning.py         # stub: backbone + readout head trained together
│   │   └── label_subsampling.py   # stub: keep a fraction of training examples (low-label regime)
│   └── run_tracking/
│       ├── run_folder.py          # create_run_folder, save_resolved_config, save_run_info, save_metrics
│       └── wandb_mirror.py        # stub; optional W&B mirroring
│
├── configs/
│   ├── pretrain_ssl.yaml          # defaults: dataset, input_transform, backbone, augmentation, ssl_objective, split, logging
│   ├── evaluate_embeddings.yaml   # defaults: task, readout_head, evaluation, split, logging
│   ├── run_heuristic.yaml
│   ├── dataset/  input_transform/  backbone/  augmentation/  ssl_objective/
│   ├── task/  readout_head/  evaluation/  split/
│   └── logging/default.yaml       # wandb.enabled: false, wandb.mode: offline
│
├── scripts/
│   ├── check_environment.py       # the ONLY script with a real body (B.9)
│   ├── download_datasets.py       # stub
│   ├── compute_dataset_statistics.py  # stub: label-dynamics table (persistence, switch %, …)
│   ├── pretrain_ssl.py            # stub (Hydra entry point, writes run folder)
│   ├── evaluate_embeddings.py     # stub: evaluation.protocol = linear_probing | fine_tuning; label_fraction
│   ├── run_heuristic.py           # stub
│   ├── aggregate_results.py       # stub: collect metrics.json across runs/ into one table
│   └── make_plots.py              # stub
│
├── slurm/
│   ├── cluster_settings/
│   │   ├── ruche.sh               # placeholders, marked TODO_CLUSTER
│   │   ├── inria.sh               # placeholders, marked TODO_CLUSTER
│   │   └── generic.sh             # placeholders, marked TODO_CLUSTER
│   ├── single_run.sbatch          # sources a cluster_settings file, then `uv run python scripts/...`
│   └── array_sweep.sbatch         # Slurm job array; one line of a sweep file per task
│
├── tests/
│   ├── conftest.py                # tiny DynamicGraph fixture (B.3)
│   ├── contracts/                 # one test_<type>_contract.py per plug-in type (10 files)
│   └── unit/
│       ├── test_dynamic_graph.py
│       ├── test_registry.py
│       ├── test_temporal_split.py # skipped until split_snapshots_by_period is implemented
│       └── test_run_folder.py
│
├── runs/README.md                 # run-folder layout of A.6; contents git-ignored
└── data/README.md                 # DATA_ROOT layout; contents git-ignored
```

Folders under `configs/`, `scripts/`, `slurm/` and `tests/` also get a README.

## B.2 Environment (`pyproject.toml`)

Use the pattern from the uv PyTorch guide. Use one optional extra per PyTorch build, mark the extras as mutually exclusive, and give each PyTorch index `explicit = true`:

```toml
[project]
name = "dygssl"
requires-python = ">=3.11,<3.12"
dependencies = [
  "torch_geometric",          # core only, no compiled extensions (see A5 in Part C)
  "hydra-core",
  "numpy",
  "pandas",
  "matplotlib",
  "scikit-learn",
  "wandb",
]

[project.optional-dependencies]
cpu   = ["torch==<PINNED>"]
cu126 = ["torch==<PINNED>"]
cu128 = ["torch==<PINNED>"]

[dependency-groups]
dev = ["pytest", "ruff", "pre-commit"]

[tool.uv]
conflicts = [[{ extra = "cpu" }, { extra = "cu126" }, { extra = "cu128" }]]

[tool.uv.sources]
torch = [
  { index = "pytorch-cpu",   extra = "cpu" },
  { index = "pytorch-cu126", extra = "cu126" },
  { index = "pytorch-cu128", extra = "cu128" },
]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
# …same for cu126, cu128
```

- **Verify before pinning (`<PINNED>`):** find the newest stable `torch` version that publishes wheels for **all three** builds (cpu, cu126, cu128) on **both Linux x86_64 and Windows** for Python 3.11. Check this against the PyTorch index pages; do not rely on memory. Report the version you found and the URLs you checked before pinning. If no single version covers all three builds, stop and ask.
- Configure `ruff` in `pyproject.toml` with `line-length = 100` and rule sets `E, F, I, UP, B, N, D` (Google docstring convention), and configure `pytest` with `testpaths = ["tests"]`.
- Run `uv lock`, and confirm that `uv sync --extra cpu` succeeds.

## B.3 Contracts to define (exact signatures)

These signatures are the heart of the scaffold. Implement them exactly. If you think one is wrong, ask before changing it. Each Protocol's docstring repeats the shapes and invariants written here.

### Data containers

```python
# src/dygssl/dynamic_graph.py
@dataclass(frozen=True)
class GraphSnapshot:
    """One discrete time step of a dynamic graph over a fixed global node set."""
    edge_index: Tensor              # long [2, num_edges_at_t]
    edge_weight: Tensor | None      # float [num_edges_at_t] or None
    node_features: Tensor           # float [num_nodes, num_features]
    active_node_mask: Tensor        # bool [num_nodes]; True if the node exists at this time step
    node_labels: Tensor | None      # long [num_nodes]; -1 = no label at this time step
    node_values: Tensor | None      # float [num_nodes, num_values]; quantities to forecast (e.g. traffic speed)

@dataclass(frozen=True)
class DynamicGraph:
    """Discrete-time dynamic graph: an ordered sequence of snapshots."""
    name: str
    snapshots: list[GraphSnapshot]
    num_nodes: int
    num_features: int
    num_classes: int                # 0 if the graph has no node labels
    def to(self, device: torch.device) -> "DynamicGraph": ...
    def up_to(self, last_snapshot_index: int) -> "DynamicGraph": ...  # snapshots[0 : last + 1]
    # plus a __post_init__ that validates shapes and dtypes and raises ValueError with a clear message

# src/dygssl/temporal_split.py
@dataclass(frozen=True)
class TemporalSplit:
    """Which snapshots belong to the training, validation and test periods."""
    train_snapshot_indices: list[int]
    val_snapshot_indices: list[int]
    test_snapshot_indices: list[int]

# src/dygssl/tasks/task_examples.py
@dataclass(frozen=True)
class TaskExamples:
    """Labelled examples of one split of one downstream task."""
    snapshot_indices: Tensor        # long [num_examples]; embeddings of this snapshot are used
    node_indices: Tensor            # long [num_examples, nodes_per_example] (1 for node tasks, 2 for links)
    targets: Tensor                 # long [num_examples] (classification) or float [num_examples, target_dim]
    subset_masks: dict[str, Tensor] # bool [num_examples] each, e.g. {"label_switch": ..., "unseen_node": ...}

@dataclass(frozen=True)
class TaskSplit:
    train: TaskExamples
    val: TaskExamples
    test: TaskExamples
```

### Protocols

```python
# datasets/protocol.py
class DynamicGraphDataset(Protocol):
    name: str
    def load(self, data_root: Path) -> DynamicGraph: ...

# input_transforms/protocol.py — applied once to the whole input before pretraining or evaluation
# (e.g. last_snapshot, aggregated_snapshot, temporal_shuffle, context_window)
class InputTransform(Protocol):
    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph: ...
    # must not modify its input; returns a new DynamicGraph

# backbones/protocol.py — implementations subclass torch.nn.Module
class DynamicGraphBackbone(Protocol):
    embedding_dim: int
    def forward(self, graph: DynamicGraph) -> Tensor: ...
    # returns float [num_snapshots, num_nodes, embedding_dim]; row t depends only on snapshots <= t

# augmentations/protocol.py — stochastic views used *inside* SSL objectives
class GraphAugmentation(Protocol):
    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph: ...
    # must not modify its input; deterministic for a fixed generator state

# ssl_objectives/protocol.py — implementations subclass torch.nn.Module;
# they own their projection heads, predictors and target encoders
@dataclass(frozen=True)
class SSLMethodTaxonomy:
    """The survey taxonomy; used to generate the methods table."""
    family: Literal["contrastive", "non_contrastive", "generative", "jepa"]
    native_graph_type: Literal["discrete_time", "continuous_time", "both"]
    view_or_target_construction: str   # one sentence, e.g. "two timespans of the same node"
    collapse_prevention: str           # e.g. "negatives", "EMA target + predictor", "reconstruction"
    paper: str                         # e.g. "Xu et al., CLDG, ICDE 2023"

@dataclass(frozen=True)
class SSLLossOutput:
    loss: Tensor                       # scalar, requires_grad
    logged_values: dict[str, float]

class SSLObjective(Protocol):
    taxonomy: SSLMethodTaxonomy
    def compute_loss(self, backbone: DynamicGraphBackbone, graph: DynamicGraph,
                     generator: torch.Generator) -> SSLLossOutput: ...
    def after_optimizer_step(self, backbone: DynamicGraphBackbone) -> None: ...
    # e.g. EMA update of a target encoder; no-op otherwise

# tasks/protocol.py
class DownstreamTask(Protocol):
    name: str
    target_kind: Literal["classification", "regression"]
    def build_split(self, graph: DynamicGraph, temporal_split: TemporalSplit,
                    generator: torch.Generator) -> TaskSplit: ...
    def output_dim(self, graph: DynamicGraph) -> int: ...
    def example_features(self, node_embeddings: Tensor, examples: TaskExamples) -> Tensor: ...
    # node_embeddings [num_snapshots, num_nodes, d] -> [num_examples, feature_dim]
    # (link prediction combines the pair of node embeddings here, e.g. Hadamard product)

# readout_heads/protocol.py — implementations subclass torch.nn.Module
class ReadoutHead(Protocol):
    def __init__(self, input_dim: int, output_dim: int) -> None: ...
    def forward(self, example_features: Tensor) -> Tensor: ...
    # [num_examples, input_dim] -> [num_examples, output_dim] (logits or predicted values)

# heuristics/protocol.py — label-free or train-label-only baselines (EdgeBank, copy-last, last value)
class TaskHeuristic(Protocol):
    supported_task: str                # a TASK_REGISTRY name
    def predict(self, graph: DynamicGraph, train_examples: TaskExamples,
                examples: TaskExamples) -> Tensor: ...
    # returns [num_examples, output_dim], same format as a readout head

# metrics/protocol.py
class Metric(Protocol):
    target_kind: Literal["classification", "regression"]
    def __call__(self, predictions: Tensor, targets: Tensor) -> float: ...

# diagnostics/protocol.py — label-free measures of the embeddings (RankMe, LiDAR, temporal smoothness)
class RepresentationDiagnostic(Protocol):
    def __call__(self, backbone: DynamicGraphBackbone, graph: DynamicGraph,
                 generator: torch.Generator) -> float: ...
```

`registry.py` contains one small generic class, `Registry`, with `register(name)` (a decorator; it raises an error on duplicate names), `get(name)` (an unknown name raises `KeyError` that lists the available names), and `names()`. It also creates the 10 instances listed in A.4. Write nothing more.

### Contract tests

Each file in `tests/contracts/` parametrises over `REGISTRY.names()`. If a registry is empty, `pytest.skip("No <component> registered yet")`. Write the checks now, even though they are skipped for now:

| Plug-in type | Checks |
|---|---|
| Dataset | returns a valid `DynamicGraph` (validation in `__post_init__` passes) |
| Input transform, augmentation | input not mutated; output valid; same generator seed → same output |
| Backbone | output shape `[T, N, embedding_dim]`, finite; **causality**: changing snapshot `t+1` leaves rows `≤ t` unchanged |
| SSL objective | finite scalar loss; gradients reach the backbone's parameters; `taxonomy` filled |
| Downstream task | example and target shapes and dtypes; train examples only use training-period snapshots; `example_features` shape |
| Readout head | output shape `[num_examples, output_dim]` |
| Heuristic | `supported_task` exists in `TASK_REGISTRY`; output shape |
| Metric | returns a Python `float` on the right target kind |
| Diagnostic | returns a finite `float` |

`tests/conftest.py` holds a real tiny fixture graph: 4 snapshots, 6 nodes, 4 features, 2 classes, with labels, values, one node inactive at `t = 0`, and one label switch. A seeded `torch.Generator` fixture goes there too.

## B.4 Template for every folder `README.md` (the module logic)

Each folder README *is* the logic document of that module. Use these sections, in this order:

```markdown
# <folder name>

## Role in the pipeline
One paragraph: what this module does, which step of docs/architecture.md it belongs to,
and which script or function calls it.

## Contract
Protocol name, signature, tensor shapes, invariants (copy from the Protocol docstring).
"None" for folders that are not plug-in points.

## What goes here / what does not
Two short bullet lists.

## How to add one
The checklist of A.4, adapted to this folder (config group name, registry name).

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
Planned components from Part D. Owners and status live in docs/task_board.md, not here.
```

Folders that are not plug-in points (`training/`, `evaluation/`, `run_tracking/`, `configs/`, `scripts/`, `slurm/`, `tests/`) use the same template. Write "None" under Contract and drop the Catalog section where it does not apply.

## B.5 `CLAUDE.md`

Keep it short. It imports the two reference documents so that there is a single source of truth:

```markdown
# DyGSSL-Bench — instructions for Claude Code

@docs/architecture.md
@docs/contributing.md

- Ask before changing any Protocol, registry or pipeline invariant.
- Before working on a component, check docs/task_board.md and the folder README.
- Report the assumptions you made at the end of each task.
```

## B.6 `docs/architecture.md` (the global logic)

Write it for a new team member who has an hour. Sections:

1. **What the benchmark does** in one paragraph: pretrain an encoder without labels on a dynamic graph, then evaluate the frozen or fine-tuned embeddings on several downstream tasks with one shared protocol.
2. **Pipeline diagram** (Mermaid), with the module that owns each step:
   `dataset → input transform → temporal split → SSL pretraining (backbone + augmentations + objective; diagnostics logged) → checkpoint in run folder → task builds examples → linear probing / fine-tuning / low-label → metrics (overall and per subset) → metrics.json → aggregate_results`.
   Heuristics plug in at the "task builds examples" step and skip pretraining.
3. **The data model**: `GraphSnapshot`, `DynamicGraph`, the fixed global node set with `active_node_mask` (which is how evolving node sets are represented), `-1` labels, `node_values`.
4. **The ten plug-in points**: the table from A.4, with one sentence per type saying *why* it is a plug-in point.
5. **Contracts in practice**: what a Protocol is, what the registry does, what the contract tests check, and the life of a new component from claim to merge.
6. **Pipeline invariants**: A.5, each with a one-line reason.
7. **How each evaluation track maps onto the code**: the table in Part D.3.
8. **Static vs dynamic, and what comes later**: static SSL baselines are a static backbone + static objective on a `last_snapshot` or `aggregated_snapshot` input transform; continuous-time graphs come later (A6).
9. **Where outputs go**: A.6.

## B.7 Root `README.md`

Sections:

1. One-paragraph purpose.
2. Layout tree with one line per folder.
3. Setup on Linux and on Windows (PowerShell): install uv, `uv sync --extra <build>`, `uv run pre-commit install`, `uv run python scripts/check_environment.py`.
4. "Choosing the CUDA build" table: extra → minimum driver CUDA version → typical hardware.
5. Running on Slurm, including setting `UV_CACHE_DIR` to scratch to avoid home quotas.
6. Links: `docs/architecture.md` (how it works), `docs/contributing.md` (how we work), `docs/task_board.md` (who does what).
7. "Open assumptions": a copy of Part C, so the team can challenge it.

## B.8 `docs/task_board.md`

Structure:

```markdown
# Task board

How to use: see docs/contributing.md, section A.8.

## People
| Initials | Name | Focus |
| TODO | TODO | TODO |      <- four rows, left for the team to fill

## Infrastructure
| ID | Item | Description | Owner | Status | PR | Notes |
| INF-01 | registry.py | ... | | todo | | |
...
```

Sections, and their ID prefixes, pre-filled with every item of Part D (all `Owner` empty, all `Status` `todo`):

- Infrastructure (`INF-`): dynamic graph container, temporal split, pretraining loop, linear probing, fine-tuning, label subsampling, run folder, W&B mirror, aggregate results, plots, dataset statistics, Slurm settings for Ruche, Slurm settings for Inria, CI.
- Datasets (`DAT-`)
- Synthetic generator (`GEN-`): one row; its owner splits it into sub-items later.
- Input transforms (`INP-`)
- Backbones (`BCK-`)
- SSL objectives (`SSL-`): one row per method, with family and native graph type in `Description`.
- Downstream tasks (`TSK-`)
- Readout heads (`RDH-`)
- Heuristics (`HEU-`)
- Metrics (`MET-`)
- Diagnostics (`DIA-`)

Items marked "to decide" in Part D get `Status` `blocked` and the note "needs team decision".

## B.9 `scripts/check_environment.py`

This is the only script with a real body. It prints the Python version, the torch version, the CUDA build of torch, whether CUDA is available, the GPU name(s), the PyG version, and the active `DATA_ROOT` and `RUNS_ROOT`. It exits with code 0.

## B.10 Acceptance checks (run all of them and report the output)

- `uv sync --extra cpu` succeeds. Also run `uv sync --extra cu128` if a GPU is available.
- `uv run python scripts/check_environment.py` exits with code 0.
- `uv run python -c "import dygssl"` succeeds, and all 10 registries are importable and empty.
- `uv run pytest` passes (contract tests are skipped because the registries are empty; unit tests pass).
- `uv run ruff check .` and `uv run ruff format --check .` are clean.
- Every folder in B.1 has a `README.md` with the sections of B.4.
- `docs/task_board.md` contains every item of Part D.
- `grep -rn "TODO_CLUSTER" slurm/` lists every placeholder that a human must fill in.
- No file name or symbol uses a banned generic name from A.2.

---

# Part C — Assumptions (decided on our behalf; challenge before changing)

| ID | Assumption | Why | How to change later |
|---|---|---|---|
| A1 | Repository `dygssl-bench`, package `dygssl`. | Matches the benchmark name DyGSSL-Bench. | Rename before the first PR. |
| A2 | Python 3.11 only. | Wide wheel availability on clusters and Windows; one version for everyone. | Widen `requires-python` after a team decision. |
| A3 | Builds offered: cpu, cu126, cu128 (**no CUDA 11.8**, team decision). `torch` is pinned to the newest stable version that ships all three on Linux and Windows (**to verify** at scaffold time). | 12.8 is required for RTX 50xx; 12.6 covers cluster nodes with older 12.x drivers. Machines whose driver only supports CUDA 11.x are not supported. | Bump the pin in one PR; add or drop an extra if the clusters' drivers change. |
| A4 | "CUDA 12.4/12.6" is served by the `cu126` extra only. No separate cu124 extra. | We do not expect a cu124 wheel for a recent torch (**to verify**). | Add a `cu124` extra if a wheel exists and a cluster needs it. |
| A5 | PyG core only (`torch_geometric`); no `pyg-lib`, `torch-scatter`, `torch-sparse`. | The compiled extensions need one wheel per torch × CUDA × OS combination, which would multiply the environment matrix. | Add them if profiling shows a need. |
| A6 | **Discrete-time first**: fixed global node set, with a per-snapshot `active_node_mask`. Continuous-time methods are run on snapshots for now. | Team decision for now; the proposal's setting is discrete-time. | Add a `TemporalEventGraph` type and a converter, then extend the Protocols. This **will** change signatures. |
| A7 | Three downstream tasks: dynamic node classification, temporal link prediction, spatiotemporal forecasting. | The supervisors' proposal lists all three. | Remove a task by deleting its registry entry. |
| A8 | Backbones run full-batch over all snapshots and return `[T, N, d]`. | Simplest contract. | Add mini-batching when real datasets require it. This **will** change the backbone signature. |
| A9 | Three evaluation protocols: linear probing (frozen backbone), fine-tuning, low-label (a fraction of training examples). They are functions in `evaluation/`, not plug-ins. | Listed in the proposal; there are only three and they are not compared as methods. | Make them a plug-in type if more appear. |
| A10 | Input configs live in a top-level `configs/` (beyond the requested src/scripts/tests/runs). `runs/` stores the resolved copy. | Hydra needs a config directory; it is kept separate from outputs. | Move it under `src/dygssl/configs/` if preferred. |
| A11 | `runs/` and `data/` are git-ignored. Their roots can be overridden with `RUNS_ROOT` / `DATA_ROOT`. | Outputs are large and cluster-specific. | Commit selected `metrics.json` files to a separate results folder if needed. |
| A12 | W&B is optional, off by default, and runs `offline` on compute nodes. | Compute nodes often have no internet access. | Flip `logging.wandb.enabled`. |
| A13 | Slurm uses plain `sbatch` templates plus job arrays, **not** `hydra-submitit-launcher`. | Transparent and works on any cluster. | Add the submitit launcher if sweeps become painful. |
| A14 | Cluster-specific values (partitions, accounts, QoS, time limits) for Ruche and Inria are **unknown**. They are left as `TODO_CLUSTER` placeholders. | Must not be invented. | Fill them in from each cluster's documentation. |
| A15 | The code is hosted on GitHub with GitHub Actions. | Default assumption. | If it is hosted on gitlab.inria.fr, translate the CI workflow and PR template. |
| A16 | Google-style docstrings; ruff for linting and formatting; no type checker yet. | Keeps tooling minimal. | Add `pyright` or `mypy` later. |
| A17 | A single `registry.py` holds all 10 registries. | One place to look. | Split it if it grows past about 100 lines. |
| A18 | SSL objectives take the backbone as an argument, so any objective can be paired with any compatible backbone. A method whose paper uses its own encoder registers that encoder as a backbone too. | Separates "what is learned" from "what encodes"; makes static vs dynamic comparisons possible. | Team decision (see Part D.4). |
| A19 | SSL pretraining uses only training-period snapshots (invariant A.5.2). | Prevents leakage; makes transfer across time measurable. | Team decision. |
| A20 | Representation diagnostics receive the backbone, the graph and a generator, so that view-based measures (e.g. LiDAR) can build their own views. | One signature for all three planned diagnostics. | Narrow it to `node_embeddings` if LiDAR is dropped. |
| A21 | Subset metrics (e.g. accuracy on label-switch transitions, unseen nodes) come from `TaskExamples.subset_masks`, so metrics stay `(predictions, targets) → float`. | Keeps metrics trivial; tasks know which examples are special. | — |
| A22 | The per-module logic lives in each folder's `README.md`, not in a separate `docs/modules/` folder. | The logic sits next to the code it describes, and is less likely to go stale. | Move to `docs/modules/` if the team prefers. |

---

# Part D — Project context (for READMEs and the task board only)

Use this part only to fill in catalogs, descriptions and task-board rows. Do not implement anything from it.

## D.1 Setting

A discrete-time dynamic graph is a sequence of snapshots. Each snapshot has a possibly evolving node set, an edge set and per-node features. The goal is an encoder trained without task labels whose node embeddings at time `t` (computed from snapshots `≤ t`) let a small readout solve several downstream tasks without retraining the encoder.

## D.2 Catalogs

**SSL objectives** (`ssl_objectives/`). Static methods are applied to a single snapshot via an input transform.

| Registry name | Method | Venue | Family | Native graph type |
|---|---|---|---|---|
| `grace` | GRACE | static | contrastive | static |
| `graph_mae` | GraphMAE | static | generative | static |
| `bgrl` | BGRL | static | non_contrastive | static |
| `node_jepa` | NodeJEPA | static | jepa | static |
| `patch_jepa` | PatchJEPA | static | jepa | static |
| `dysubc` | DySubC | arXiv 2021 | contrastive | continuous_time |
| `ddgcl` | DDGCL | CIKM 2021 | contrastive | continuous_time |
| `cldg` | CLDG | ICDE 2023 | contrastive | continuous_time |
| `idol` | IDOL | KDD 2024 | contrastive | both |
| `dyg2vec` | DyG2Vec | TMLR 2024 | non_contrastive | continuous_time |
| `mask_dgnn` | MaskDGNN | IJCAI 2025 | generative | discrete_time |
| `sg_jepa` | SG-JEPA | 2026 | jepa | discrete_time |
| `dyg_wm` | DyG-WM | arXiv 2026 | jepa | discrete_time |
| Optional, later: `pt_dgnn` (PT-DGNN, Neurocomputing 2022, generative, CTDG), `stdgl` (STDGL, WSDM 2024, contrastive, DTDG), `s2t` (S2T, TNNLS 2024, contrastive, CTDG), `dvgmae` (DVGMAE, TNNLS 2025, generative), `world_as_graph` (World-as-Graph, 2026, jepa) |||||

For static methods with no single paper venue in this file, write `TODO: add citation` in the README.

**Datasets** (`datasets/`), with the label used for node classification:

| Registry name | Label | Granularity |
|---|---|---|
| `reddit` | user banned (state) | 30 snapshots |
| `wikipedia` | user banned (state) | 30 snapshots |
| `mooc` | student dropout (state) | 30 snapshots |
| `nyc_taxi` | zone congested | hourly |
| `bts_flights` | airport delayed | daily |
| `music` | dominant genre (5 classes) | monthly |
| `dblp_s` | research area | yearly |
| `gossipcop` | fake-news reader | weekly |
| `synthetic` | controlled generator (`datasets/synthetic/`), parameters varied one at a time | — |

Datasets for spatiotemporal forecasting: **to decide**.

**Input transforms** (`input_transforms/`): `identity`, `last_snapshot`, `aggregated_snapshot`, `temporal_shuffle` (control: destroys temporal order), `context_window` (keep the last `k` snapshots).

**Backbones** (`backbones/`): `feature_only_mlp` (ignores edges), `per_snapshot_gcn` (static GNN applied to each snapshot independently). The dynamic backbone(s) shared across methods: **to decide**.

**Augmentations** (`augmentations/`): filled per method as SSL objectives are implemented (e.g. edge dropping, feature masking, timespan sampling). No pre-filled list.

**Downstream tasks** (`tasks/`): `node_classification` (dynamic: label at `t+1`; subsets `label_switch`, `unseen_node`), `link_prediction` (will edge `(i, j)` exist at `t+1`; negative sampling `random | historical | inductive`), `forecasting` (future `node_values`).

**Readout heads** (`readout_heads/`): `linear`, `mlp`.

**Heuristics** (`heuristics/`): `copy_last_label` (node classification; the "persistence floor"), `edgebank` (link prediction), `last_value` (forecasting).

**Metrics** (`metrics/`): classification: `accuracy`, `macro_f1`, `auroc`, `auprc`; regression: `mae`, `rmse`. Accuracy on label switches is `accuracy` computed on the `label_switch` subset (A21).

**Diagnostics** (`diagnostics/`): `rankme` (effective rank, Garrido et al. 2023), `lidar` (Thilak et al., ICLR 2024), `temporal_smoothness` (definition **to decide**). They are logged during pretraining and stored in `training_curve.csv`.

## D.3 Evaluation tracks → code

| Track | How it is run |
|---|---|
| Linear probing | `evaluate_embeddings.py`, `evaluation.protocol=linear_probing` |
| Fine-tuning | `evaluate_embeddings.py`, `evaluation.protocol=fine_tuning` |
| Low-label regime | either protocol with `evaluation.label_fraction < 1` |
| Static SSL baseline | static backbone + static objective + `input_transform=last_snapshot` or `aggregated_snapshot` |
| Untrained encoder | any backbone + `ssl_objective=none` (frozen random weights) |
| Heuristics | `run_heuristic.py` |
| Transfer across time | evaluate on later snapshots than those used for pretraining (`split` config) |
| Transfer across datasets / tasks | `evaluate_embeddings.py` with a pretraining run from another dataset or another `task` |
| Diagnostics | logged by the pretraining loop every `diagnostics.every_n_epochs` |

## D.4 Open design questions (record them in `docs/architecture.md` under "Open questions"; do not resolve them)

- Which dynamic backbone(s) are shared across methods, and whether each method may also run with its native encoder (A18).
- How continuous-time methods are adapted to snapshots (A6).
- Which datasets are used for forecasting.
- The working definition of temporal smoothness.
