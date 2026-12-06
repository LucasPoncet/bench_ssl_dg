# Plan: one full DyGSSL-Bench pipeline with DELOS (JEPA) on MOOC

Status: **implemented (blocks 0–8 and 10), smoke-tested on the laptop, not committed. Block 9 (Slurm) is run by hand: see "How to run" at the end.**
Source read: Yelizaveta's repo `example/delos/` (commit `841f0a2`). File references below point there.

This port also serves as **the reference example** Yeli asked for: it shows how a method from
another codebase becomes plug-in components of the benchmark. Its last block writes that up
(see block 9).

## Goal

Run every stage of `docs/architecture.md` end to end, with one component per plug-in point:

```
mooc → identity → temporal split → DELOS pretraining (early stopping on val, rankme logged)
     → checkpoint → node_classification examples → linear probing at label fractions 1 / 10 / 100 %
     → AUROC / AUPRC, overall + label_switch / unseen_node subsets → metrics.json
copy_last_label heuristic on the same split → metrics.json  (the floor to beat)
```

**Where it runs:** on the Slurm GPU clusters, through `slurm/single_run.sbatch`. The laptop only
runs a **smoke test** (`smoke=true`): the same code path on MOOC with 1 epoch, a few windows and
a capped number of probe epochs, to check that it runs end to end and writes its run folders.

Out of scope: other datasets or methods, fine-tuning, link prediction, forecasting, hyperparameter
sweeps, aggregation tables. Report only AUROC and AUPRC for now.

## Decisions taken (your answers)

| # | Decision |
|---|---|
| 1 | Target encoder: **EMA** (her `jepa_ema` arm). What we probe is still open; see Q1 below. |
| 2 | Dataset: **MOOC** (JODIE `mooc.csv`, downloaded into `data/mooc/`). |
| 3 | A new method, **`delos`**, in the **jepa** family, discrete-time. It gets a new task-board row. It stays itself, not merged into another catalog entry. |
| 4 | The augmentation group becomes optional (`optional augmentation: null`). Q4 below explains why DELOS's masking is not a `GraphAugmentation`. |
| 5 | Strict: inputs only up to t; training examples only where t + 1 is also in the training period. |
| 6 | Split ratios and window sizes come from the config. Q6 below explains windows. |
| 7 | **Early stopping** on the validation loss, then restore the best checkpoint. |
| — | Metrics: AUROC and AUPRC only. Both untracked delos copies are git-ignored; the `MET-05` typo is reverted. |
| Q1 | **Option B**: the `delos` backbone (GCN + predictor) is what we probe. No "probe inside the test split" mode. |
| Q1 | The probe is fitted on **1 %, 10 % and 100 %** of the training examples (`evaluation.label_fraction` = 0.01 / 0.1 / 1.0). Same validation and test examples in all three. |
| Q6 | Split like hers: **70 / 10 / 20**, on the target snapshot. Configurable; may change later. |
| — | **Runs on the Slurm clusters**; the laptop only runs a smoke test. |

## Answers to your questions: how her repo does it, and what we do

### Q1. "Don't we do a linear probe on the MOOC test set to assess the JEPA?"

Yes, but her probe differs from ours in two ways (`scripts/dblp/run_block_probe.py`).

**Where the probe is fitted.** She builds windows from the **test split only**, then splits
*those test windows* 70/30 by window (`_train_test_split_by_window`, seed 0). The probe is
trained on 70% of the test windows and scored on the other 30%. Probe details: logistic, Adam,
200 epochs, lr 1e-2, weight decay 1e-4, features standardised on the probe-train rows. So her
probe never sees the training period. It measures whether the test-period latents are linearly
separable.

Ours (A.5.2, `evaluation/linear_probing.py`): fit on the training period, pick the epoch on
validation, score on test. This is stricter, and it measures transfer across time. **The two
numbers will not be comparable.** Decided: our protocol only, no mode reproducing hers.

**What is probed.** She probes three latent columns on the same rows:

| Column | What it is |
|---|---|
| `jepa` (her headline) | The predictor's forecast latent for step t + 1, given the window ending at t |
| `encoder_last` | The encoder at the last history step t (copy-last) |
| `encoder_oracle` | The encoder at step t + 1, which has seen the answer; an upper bound |

Her reported statistic is `gap = jepa − encoder_last`, per seed.

This matters because of what the encoder is (see "What is the backbone"): her `gcn` encoder sees
**one snapshot at a time**. All temporal modelling lives in the **predictor**. If we only probe
the backbone, we probe a GCN on snapshot t. JEPA training influences it only through gradients,
and the probe never uses what the predictor learned about time.

Two options:

- **A. Backbone = the GCN only.** It fits the current plan unchanged, but it only measures
  `encoder_last`.
- **B. Backbone = "GCN + DELOS predictor"**, registered as backbone `delos` (A18 allows a
  method's own encoder). `forward(graph)` returns, for each t, the predictor's forecast latent for
  t + 1, computed from the window ending at t, with no node masked. It is causal: only snapshots
  ≤ t are used. Probing it gives her **`jepa` column**. `encoder_last` is the same checkpoint
  probed through its GCN alone, a second evaluation run, no retraining.
  - Cost: the `delos` objective then needs the `delos` backbone. The SSL contract test currently
    pairs every objective with every backbone, so it must learn "compatible backbones only". That
    is a contract-test change, so it needs your OK.
  - For t < 3, before a full 3-step history exists, either use a shorter history or drop those
    examples (she drops them: windows start at 0, so the first target is t = 3).

**Chosen: B.**

#### Does B change anything in the long run for other models and comparisons?

- **Other methods: no change.** Each method still either uses a shared backbone or registers its
  own. Evaluation is identical for everyone: `backbone.forward(graph)` → `[T, N, d]` → task →
  head → metrics.
- **Comparisons stay apples to apples on the protocol.** What differs is the *meaning* of row t:
  - for DELOS it is a forecast of t + 1 built from snapshots ≤ t;
  - for most other methods it is a summary of snapshots ≤ t.

  Both are causal, and both are used to predict the label at t + 1, so the comparison is fair.
  The forecast is DELOS's contribution, not an advantage given by the protocol. The results table
  should still say, per method, what feeds the probe.
- **Keeping backbone comparisons possible (A18).** The `delos` backbone does not hard-code its
  GCN. It takes an **inner encoder by registry name** (`backbone.encoder: per_snapshot_gcn`). When
  the team picks the shared dynamic backbone (BCK-03), DELOS can run on it with no new code. Its
  `encoder_last` control is the same checkpoint evaluated through the inner encoder only
  (`backbone.output: encoder`), with no retraining.
- **The one shared thing that changes: the SSL contract test.** Today it pairs every objective
  with every backbone, and the `delos` objective only works with the `delos` backbone. The
  proposed fix is to add one attribute to the `SSLObjective` Protocol:
  `compatible_backbones: tuple[str, ...] | None` (None = any backbone). The contract test then
  pairs each objective only with its compatible backbones. Every existing objective sets `None`
  and is unaffected. It is a **Protocol change**, so it needs the team's OK. I'll make it in its
  own commit-sized change, so it is easy to review or revert.

### What exactly is the backbone?

One GCN **module** with 2 layers (`src/world_models/delos_encoder.py`, `GCNNodeEncoder`):
`Linear(F → 128)` → neighbour aggregation → GELU → `Linear(128 → 128)` → neighbour aggregation.
The **same weights** are applied to every snapshot separately. It is not one GCN per layer and
not one GCN per snapshot. Her MOOC settings: `ENC_KIND=gcn`, hidden 128, latent 128
(`scripts/dblp/_dataset_config.sh`).

It has no memory across time. Her repo also has temporal encoders (`tgcn`, `dysat`, …), but the
classification pipeline uses `gcn`.

Ours: `backbones/per_snapshot_gcn.py`, the same two layers with PyG's sparse `GCNConv`. With
option B it becomes the encoder inside the `delos` backbone.

### Q4. Masking as an augmentation?

DELOS masks in two places:

1. **Inside the predictor (always on).** The history (t ≥ 1) of k nodes and the whole future are
   replaced by a learned mask token, on **latent tokens**. This is part of the model, not a
   graph → graph transform.
2. **Context masking (her `--mask_encoder_input`, off in `jepa_ema`).** It zeroes the masked
   nodes' features and removes their edges for t ≥ 1 *before* the encoder. That one is a graph
   transform. But the predictor must hide **the same nodes**, and `GraphAugmentation` returns only
   a graph, not which nodes it hid. Turning it into an augmentation would need a Protocol change.

So: `augmentation: null` now. Context masking can become an objective flag later, which is how
she does it.

### Q5. Labels at t + 1, and link prediction

The rule is the same for every task: **inputs (snapshots, features, labels) only up to t**. What
the "target at t + 1" is depends on the task, and each task builds it in `build_split`:

- Node classification: the target is the node's label at t + 1. The label at t can be an
  *input* (that is exactly what `copy_last_label` uses).
- Link prediction: the target is whether edge (i, j) exists at t + 1. Edges and labels up to t
  can be inputs. You're right that some protocols do use them, for example TGB's "historical"
  negatives are edges seen before t. Using anything from t + 1 is leakage.

So nothing to decide now; each task documents what it feeds as input.

### Q6. What windows are, and how we handle them

Her model never processes the whole timeline at once. It works on **windows** of
`history_size + num_preds` consecutive snapshots (MOOC: 3 + 1 = 4). Windows slide with stride 1.

- **Her split** (`src/custom_codes/dtdg/dataset.py`, `global_window_starts`): the split is on the
  **target** step, 70 / 10 / 20 by default. A window belongs to the split of its target step, and
  its history may reach into the previous split's tail. That is causal input, not leakage.
- **Her training** batches 8 shuffled windows per step (AdamW, lr 5e-4).

Ours is the same windows, cut in a different place:

- The backbone runs over all training snapshots at once (A8). For a per-snapshot GCN, encoding
  once and slicing gives exactly the same latents as encoding each window.
- `delos.compute_loss` samples a batch of window starts with the generator, slices the
  latents, and runs the predictor on the batch.
- One epoch = all train-target windows, shuffled with the generator, in batches of
  `windows_per_step` (default 8). That is her epoch.

Config keys: `split.train_fraction`, `split.val_fraction`, `ssl_objective.history_size`,
`ssl_objective.num_preds`, `ssl_objective.windows_per_step`.

**Split default:** your 70/15/15, or **her 70/10/20** so our runs line up with hers? I'd use hers.

### Q7. Early stopping: how she does it

In `src/train/train_delos.py` (`_update_best`): after each epoch she computes the JEPA loss on the
validation windows. She saves `best.ckpt` when it improves by more than `min_delta`, stops after
`patience` epochs without improvement (default 20), and probes `best.ckpt`.

She notes a weakness herself (`_save_snapshot` docstring): with an EMA target, the validation
loss is measured against a **moving target**, so it is loosely tied to probe quality. She works
around it with periodic snapshots probed on validation.

Ours: the same rule (validation JEPA loss, `patience`, `min_delta` in config, restore best). The
pretraining loop gets the validation windows (targets in the validation period, history
possibly from the training tail). That is model selection on validation, which A.5.2 allows.
Snapshot-based selection: later, if needed.

### Memory: sparse or dense

**Her repo:**
- Adjacency is **dense**: `(B, T, N, N)` bool, plus a float32 normalised copy for the GCN
  (`normalize_adjacency`).
- The predictor's attention is **sparse by default** (`--attn_impl sparse`: an edge list with
  gather/scatter, linear in the number of allowed pairs).
- She prints her own estimate of the dense part: `batch × T × N² × 5` bytes
  (`train_delos.py`). For MOOC (N = 7,144, T = 4, batch 8) that is about **8.2 GB** before the
  model. Her Slurm jobs ask for 1 GPU and 48 GB RAM, so it fits there.

**On the clusters** dense would fit, but it gains nothing. Each MOOC snapshot has only about
412k events / 30 bins ≈ 14k interactions, so a sparse `edge_index` is thousands of times smaller
than an N × N matrix. The memory saved goes to larger window batches, and the same code also fits
the laptop smoke test and larger datasets (Reddit, Wikipedia) later.

**Choice:** sparse everywhere. `GCNConv` on `edge_index` for the encoder; her sparse attention
for the predictor (one window = 4 × 7,144 ≈ 28.6k tokens). The dense attention path is kept
**only inside a unit test**, to check that sparse = dense on a tiny graph.

## Mapping onto our contracts (option B)

| Piece | File | Registry name |
|---|---|---|
| JODIE CSV, equal-width binning, 8 graph statistics + mean-pooled edge features, `state` labels (cumulative dropout; items −1), active = interacted in the bin | `datasets/mooc.py` | `mooc` |
| 2-layer shared GCN | `backbones/per_snapshot_gcn.py` | `per_snapshot_gcn` |
| Sparse spacetime attention + `DELOSPredictor` (`node_mask`) | `backbones/delos_predictor.py` (an `nn.Module`, not registered) | — |
| Inner encoder (by registry name, default `per_snapshot_gcn`) + predictor; forward = forecast latent for t + 1, or the inner encoder's latents with `output: encoder` | `backbones/delos.py` | `delos` |
| EMA target, window sampling, masked-history + future latent MSE | `ssl_objectives/delos.py` | `delos` |
| Node classification at t + 1, subsets `label_switch` / `unseen_node` | `tasks/node_classification.py` | `node_classification` |
| Linear head; AUROC; AUPRC; copy-last floor; RankMe; identity | `readout_heads/linear.py`, `metrics/auroc.py`, `metrics/auprc.py`, `heuristics/copy_last_label.py`, `diagnostics/rankme.py`, `input_transforms/identity.py` | as named |

### Deviations from her code (go into the module docstrings)

- Not ported: continuous time, edge head, the dense attention path, `hier`, `input_delta`,
  `linear_skip`, `residual_head`, VICReg/SIGReg, community masking, change weighting, horizon
  normalisation, context masking. All are off in `jepa_ema`.
- Randomness: her training-time node mask uses the global RNG (`torch.randperm`). Ours uses the
  `generator` passed in (A.5.3).
- Probe protocol: train / val / test periods instead of her 70/30 split of the test windows (Q1).
- Adjacency: sparse `edge_index` instead of dense `(T, N, N)`.

### Implementation choices to log (not decisions)

- **Softmax with no allowed key.** Kept her rule: every token may always attend to itself (the
  diagonal is always allowed), so no softmax row is empty and inactive tokens cannot produce NaNs.
- **Encoder and predictor latent sizes** both 128, as in her MOOC config; predictor depth 4, 4
  heads, MLP 512, 10 masked nodes, EMA momentum 0.996, AdamW lr 5e-4, gradient clipping 1.0.

## Blocks (each ends with its tests passing)

| Block | Builds | Closes with |
|---|---|---|
| 0 | Task-board claims; new rows `SSL-19 delos` and `BCK-04 delos`; `compatible_backbones` Protocol addition + contract-test update (separate change) | Contract tests still pass |
| 1 | `split_snapshots_by_period` | Un-skip `tests/unit/test_temporal_split.py` |
| 2 | `datasets/mooc.py` + MOOC in `download_datasets.py` | Unit test on a small hand-written JODIE CSV (bins, active, cumulative labels, items −1); dataset contract on the real file (skipped in CI) |
| 3 | `per_snapshot_gcn` | Backbone contract |
| 4 | Sparse attention + predictor | Sparse = dense SDPA on a tiny case; no NaN with inactive tokens; masked nodes hidden for t ≥ 1; output shape |
| 5 | `delos` objective + `delos` backbone | Objective contract; loss = 0 when prediction = target; EMA step is exactly (1 − m); same seed → same loss; `delos` backbone causality |
| 6 | Identity, RankMe, pretraining loop with early stopping, `pretrain_ssl.py`, configs | Contracts; smoke run on the tiny graph writes a complete run folder; early stopping restores best weights |
| 7 | Task, linear head, AUROC, AUPRC, copy-last heuristic | Contracts; subset masks correct on the tiny graph (one switch, one late node) |
| 8 | Linear probing, label subsampling (1 / 10 / 100 %), `evaluate_embeddings.py`, `run_heuristic.py`, `smoke=true` option | Unit test: subsampling keeps the right count, is seeded, and touches only training examples. **Smoke test on the laptop**: pretrain → evaluate (×3 fractions) → heuristic writes five run folders. |
| 9 | Slurm: a sweep file for the real run (1 pretraining, 3 evaluations, 1 heuristic) through `array_sweep.sbatch`; fill the `TODO_CLUSTER` values of the cluster you name | **Full run on the cluster**: five run folders on MOOC with test AUROC/AUPRC overall and per subset |
| 10 | `docs/porting_a_method.md`: the DELOS port as the worked example for Yeli and the team | — |

Evaluation runs depend on the pretraining run's folder path (`pretraining_run=...`), so the
sweep submits the pretraining job first and the evaluations with `--dependency=afterok`.

Expected at the end: with cumulative `state` labels, `copy_last_label` is near-perfect overall and
fails on `label_switch`. **That subset is where DELOS has to win.**

**Measured (smoke test): this expectation was wrong on MOOC.** No student labelled 1 at t is active
at t + 1 (a student who dropped out never acts again), so every positive example is a
`label_switch`: `copy_last_label` scores AUROC 0.5 and AUPRC = the positive rate (0.158 on test).
The task on MOOC is "will this active student drop out in the next bin".

## Still open

Nothing blocking. Resolved: cluster runs are done by hand (no `cluster_settings` filled);
`compatible_backbones` was approved and added.

## How to run

Each run is one preset of `configs/experiment/` (see `configs/README.md`); keys written after
`+experiment=...` still override it (e.g. `seed=1 device=cpu`).

Laptop smoke test (about 2 minutes on the RTX 5070 Ti):

```bash
uv run python scripts/download_datasets.py mooc
uv run python scripts/pretrain_ssl.py +experiment=pretrain_delos_mooc_smoke
uv run python scripts/evaluate_embeddings.py +experiment=probe_dropout experiment_name=smoke     pretraining_run=<printed run folder> evaluation.label_fraction=0.01   # then 0.1 and 1.0
uv run python scripts/evaluate_embeddings.py +experiment=probe_dropout experiment_name=smoke     pretraining_run=<...> +backbone_overrides.output=encoder             # encoder control
uv run python scripts/run_heuristic.py +experiment=heuristic_mooc experiment_name=smoke
```

Full run on a cluster: the same commands with `+experiment=pretrain_delos_mooc` (up to 100 epochs
× 20 steps, patience 20) and without `experiment_name=smoke`, each through
`slurm/single_run.sbatch` once that cluster's `slurm/cluster_settings/<cluster>.sh` is filled.
Submit the pretraining first; the evaluations need its run folder path (`pretraining_run=`).

Smoke-test numbers (3 × 3 steps only, not meaningful): test AUROC 0.63–0.64 for `forecast`,
0.58 for `encoder`, 0.50 for `copy_last_label`.
