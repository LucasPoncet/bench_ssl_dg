# DyGSSL-Bench — architecture

How the benchmark works, for a new team member with an hour. The conventions (how we work)
are in [contributing.md](contributing.md); who does what is in [task_board.md](task_board.md);
the logic of each module is in its folder's `README.md`.

## 1. What the benchmark does

DyGSSL-Bench compares self-supervised learning (SSL) methods on discrete-time dynamic graphs.
An encoder (backbone) is first pretrained **without labels** on the training period of a dynamic
graph, using one SSL objective. Its node embeddings at time `t`, computed only from snapshots
`≤ t`, are then evaluated on several downstream tasks (dynamic node classification, temporal link
prediction, spatiotemporal forecasting). The backbone is either frozen (linear probing), trained
together with the readout (fine-tuning), or given only a fraction of the labels (low-label regime).
Every method goes through the same protocol, so that differences come from the method and not from
the evaluation code.

## 2. Pipeline

```mermaid
flowchart TD
    dataset["Dataset<br/><code>datasets/</code>"] --> temporal_split["Temporal split<br/><code>temporal_split.py</code>"]
    temporal_split --> input_transform["SSL input transform<br/><code>input_transforms/</code>"]
    input_transform --> pretraining["SSL pretraining<br/><code>training/pretraining_loop.py</code><br/>backbone (<code>backbones/</code>)<br/>+ augmentations (<code>augmentations/</code>)<br/>+ objective (<code>ssl_objectives/</code>)<br/>diagnostics logged (<code>diagnostics/</code>)"]
    pretraining --> checkpoint["Checkpoint in run folder<br/><code>run_tracking/run_folder.py</code>"]
    checkpoint --> task_examples["Task builds examples<br/><code>tasks/</code>"]
    temporal_split --> task_examples
    task_examples --> evaluation["Linear probing / fine-tuning / low-label<br/><code>evaluation/</code> + <code>readout_heads/</code>"]
    task_examples --> heuristics["Heuristic baselines<br/><code>heuristics/</code> (no pretraining)"]
    evaluation --> metrics["Metrics, overall and per subset<br/><code>metrics/</code>"]
    heuristics --> metrics
    metrics --> metrics_json["metrics.json in run folder"]
    metrics_json --> aggregate["<code>scripts/aggregate_results.py</code>"]
```

Three scripts drive it: `scripts/pretrain_ssl.py` (dataset → checkpoint), `scripts/evaluate_embeddings.py`
(checkpoint → `metrics.json`) and `scripts/run_heuristic.py` (dataset → `metrics.json`, skipping
pretraining). Heuristics plug in at the "task builds examples" step.

## 3. The data model

Defined in `src/dygssl/dynamic_graph.py`.

- A **`GraphSnapshot`** is one time step: `edge_index` (long `[2, num_edges_at_t]`), optional
  `edge_weight` (float `[num_edges_at_t]`), `node_features` (float `[num_nodes, num_features]`),
  `active_node_mask` (bool `[num_nodes]`), optional `node_labels` (long `[num_nodes]`) and optional
  `node_values` (float `[num_nodes, num_values]`).
- A **`DynamicGraph`** is an ordered list of snapshots plus `name`, `num_nodes`, `num_features`,
  `num_classes` (0 if unlabelled). Its `__post_init__` validates every snapshot and raises
  `ValueError` with a clear message. `up_to(t)` keeps snapshots `0..t`; `to(device)` copies it.
- **Fixed global node set.** Every snapshot is indexed over the same `num_nodes` nodes. A node
  that does not exist yet (or any more) at time `t` has `active_node_mask[t] = False`. This is how
  evolving node sets are represented (A6).
- **Labels can be missing**: `-1` in `node_labels` means "no label at this time step".
- **`node_values`** hold the real-valued quantities to forecast (e.g. traffic speed).
- `TemporalSplit` (`temporal_split.py`) lists the snapshot indices of the training, validation
  and test periods. `TaskExamples` / `TaskSplit` (`tasks/task_examples.py`) hold the labelled
  examples of a task.

## 4. The ten plug-in points

A plug-in point is where the benchmark compares interchangeable components.

| Plug-in type | Folder | Protocol | Registry | Why it is a plug-in point |
|---|---|---|---|---|
| Dataset (real or synthetic) | `datasets/` | `DynamicGraphDataset` | `DATASET_REGISTRY` | Every method is run on every dataset, including the controlled synthetic generator. |
| Input transform | `input_transforms/` | `InputTransform` | `INPUT_TRANSFORM_REGISTRY` | Static baselines and temporal controls (shuffle, window) are the same pipeline with a different input. |
| Backbone (encoder) | `backbones/` | `DynamicGraphBackbone` | `BACKBONE_REGISTRY` | Separates "what encodes" from "what is learned", so objectives can be compared on the same encoder. |
| Augmentation (SSL view) | `augmentations/` | `GraphAugmentation` | `AUGMENTATION_REGISTRY` | Several methods share view constructions; making them components lets us ablate them. |
| SSL objective (method) | `ssl_objectives/` | `SSLObjective` | `SSL_OBJECTIVE_REGISTRY` | The methods are what the benchmark compares. |
| Downstream task | `tasks/` | `DownstreamTask` | `TASK_REGISTRY` | Each embedding is evaluated on several tasks with one protocol. |
| Readout head | `readout_heads/` | `ReadoutHead` | `READOUT_HEAD_REGISTRY` | Linear vs MLP readout changes what "good embeddings" means; it must be a controlled choice. |
| Heuristic baseline | `heuristics/` | `TaskHeuristic` | `HEURISTIC_REGISTRY` | Each task needs a non-learned floor (persistence, EdgeBank) to show what SSL adds. |
| Metric | `metrics/` | `Metric` | `METRIC_REGISTRY` | Tasks are scored with several metrics, overall and per subset. |
| Representation diagnostic | `diagnostics/` | `RepresentationDiagnostic` | `DIAGNOSTIC_REGISTRY` | Label-free measures (RankMe, LiDAR, temporal smoothness) are compared against downstream scores. |

## 5. Contracts in practice

- A **Protocol** (`protocol.py` in each plug-in folder) is a `typing.Protocol`: it states the exact
  method signatures, tensor shapes and invariants. A component satisfies it by having those
  methods; it does not inherit from it.
- The **registry** (`src/dygssl/registry.py`) maps a snake_case name to a class. A component
  registers itself with a decorator, e.g. `@SSL_OBJECTIVE_REGISTRY.register("cldg")`, and its
  folder's `__init__.py` imports it so that the decorator runs. Configs then select it by name
  (`ssl_objective=cldg`); `get` on an unknown name lists the available ones.
- The **contract tests** (`tests/contracts/test_<type>_contract.py`) run automatically on every
  registered component, on the tiny graph of `tests/conftest.py`: shapes and dtypes, no input
  mutation, determinism for a seed, backbone causality, gradients reaching the backbone, train
  examples restricted to the training period, and so on. A component that fails its contract test
  is not merged. While a registry is empty, its tests are skipped.
- **Life of a new component**: claim its row in `task_board.md` (small PR) → one file in the plug-in
  folder, implementing the Protocol and registered → import in `__init__.py` → config file in
  `configs/<group>/` → `uv run pytest tests/contracts` → PR with the review checklist → squash merge
  → row set to `done`.

## 6. Pipeline invariants

1. **Causality**: embeddings at snapshot `t` depend only on snapshots `≤ t`. Otherwise the
   embeddings see the future, and dynamic tasks become trivial. Checked by the backbone contract test.
2. **No leakage**: SSL pretraining sees only training-period snapshots; readout heads are fitted on
   training examples only; model selection uses validation examples only. Otherwise test scores
   are optimistic, and transfer across time cannot be measured.
3. **Explicit randomness**: all randomness in augmentations, objectives, tasks and heuristics comes
   from the `torch.Generator` passed in. This makes runs reproducible and contract tests deterministic.
4. **One run, one folder**: every training or evaluation script writes exactly one run folder and
   never overwrites one. Every number in a table can then be traced to its config and code version.

## 7. How each evaluation track maps onto the code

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

## 8. Static vs dynamic, and what comes later

- Split the original chronology before transforming the SSL inputs. Temporal controls shuffle
  or shorten only the training history. Temporal validation keeps its chronological context.
- A **static SSL baseline** (GRACE, GraphMAE, BGRL, NodeJEPA, PatchJEPA) uses a static backbone
  and objective. `last_snapshot` or `aggregated_snapshot` reduces each of train and validation
  independently to a one-snapshot `DynamicGraph`, without training context in validation.
- Downstream evaluation always uses the original graph and split. Static backbones encode each
  snapshot independently, so every baseline is scored on the same `t` to `t+1` examples.
- **Continuous-time graphs come later** (A6). For now, continuous-time methods (DySubC, DDGCL,
  CLDG, DyG2Vec, ...) are run on snapshots. Supporting event streams means adding a
  `TemporalEventGraph` type and a converter, then extending the Protocols; this **will** change
  signatures.
- Backbones run full-batch over all snapshots (A8). Mini-batching will change the backbone signature.

## 9. Where outputs go

Every run writes one folder (see `runs/README.md` and `contributing.md`, A.6):

```
runs/<experiment_name>/<YYYY-MM-DD_HH-MM-SS>_<dataset>_<backbone>_<ssl_objective>_seed<seed>/
├── config.yaml          # fully resolved Hydra config
├── run_info.json        # git commit, dirty flag, timing, host, Slurm job, versions, GPU
├── metrics.json         # final metrics, per task, per split, per evaluation protocol
├── training_curve.csv   # one row per logged step/epoch (losses + diagnostics)
├── plots/
└── checkpoints/
```

The root is `${oc.env:RUNS_ROOT,runs}` (scratch on clusters). W&B is optional and off by default;
when on, it mirrors the run folder, which stays the source of truth. `scripts/aggregate_results.py`
collects every `metrics.json` into one table.

## Open questions

These are recorded, not resolved; each needs a team decision.

- Which dynamic backbone(s) are shared across methods, and whether each method may also run with
  its native encoder (A18).
- How continuous-time methods are adapted to snapshots (A6).
- Which datasets are used for forecasting.
- The working definition of temporal smoothness.
