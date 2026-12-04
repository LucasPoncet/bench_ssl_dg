# DyGSSL-Bench — contributing conventions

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
- Commit messages are in the imperative and say what and why: `Add CLDG objective (temporal-view contrastive)`.
- Run `uv run ruff check --fix .` and `uv run ruff format .` before committing (CI checks both).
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

