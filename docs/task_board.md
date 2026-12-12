# Task board

How to use: see docs/contributing.md, section A.8.

## People

| Initials | Focus |
|---|---|
| YF | TODO |
| HM | TODO |
| LP | TODO |
| JB | TODO |

## Infrastructure

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| INF-01 | dynamic graph container | `dynamic_graph.py`: GraphSnapshot, DynamicGraph, validation | | todo | | scaffolded with tests; review |
| INF-02 | temporal split | `split_snapshots_by_period` in `temporal_split.py`; unskip `tests/unit/test_temporal_split.py` | LP | in review | | DELOS reference pipeline |
| INF-03 | pretraining loop | `training/pretraining_loop.py` + `scripts/pretrain_ssl.py` | LP | in review | | DELOS reference pipeline |
| INF-04 | linear probing | `evaluation/linear_probing.py` | LP | in review | | DELOS reference pipeline |
| INF-05 | fine-tuning | `evaluation/fine_tuning.py` | | todo | |  |
| INF-06 | label subsampling | `evaluation/label_subsampling.py` (low-label regime) | LP | in review | | DELOS reference pipeline |
| INF-07 | run folder | `run_tracking/run_folder.py` (A.6) | | todo | | scaffolded with tests; review |
| INF-08 | W&B mirror | `run_tracking/wandb_mirror.py` (optional, off by default) | | todo | |  |
| INF-09 | aggregate results | `scripts/aggregate_results.py`: all metrics.json into one table | | todo | |  |
| INF-10 | plots | `scripts/make_plots.py` | | todo | |  |
| INF-11 | dataset statistics | `scripts/compute_dataset_statistics.py`: label-dynamics table (persistence, switch %, ...) | | todo | |  |
| INF-12 | Slurm settings for Ruche | fill every TODO_CLUSTER in `slurm/cluster_settings/ruche.sh` | YF | todo | |  |
| INF-13 | Slurm settings for Inria | fill every TODO_CLUSTER in `slurm/cluster_settings/inria.sh` | YF | todo | |  |
| INF-14 | CI | `.github/workflows/tests.yml` (ruff + pytest, Linux and Windows, CPU); branch protection on main | | todo | | workflow scaffolded; enable branch protection |
| INF-15 | untrained-encoder control | `ssl_objective=none` (D.3): frozen random backbone; handled in `scripts/pretrain_ssl.py`, not a registered objective | | todo | |  |

## Datasets

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| DAT-01 | `reddit` | label: user banned (state); 30 snapshots | YF | todo | |  |
| DAT-02 | `wikipedia` | label: user banned (state); 30 snapshots | YF | todo | |  |
| DAT-03 | `mooc` | label: student dropout (state); 30 snapshots | LP | in review | | DELOS reference pipeline |
| DAT-04 | `nyc_taxi` | label: zone congested; hourly | | todo | |  |
| DAT-05 | `bts_flights` | label: airport delayed; daily | | todo | |  |
| DAT-06 | `music` | label: dominant genre (5 classes); monthly | YF | todo | |  |
| DAT-07 | `dblp_s` | label: research area; yearly | YF  | todo | |  |
| DAT-08 | `gossipcop` | label: fake-news reader; weekly | YF | todo | |  |
| DAT-09 | forecasting datasets | datasets for spatiotemporal forecasting (to decide) | | blocked | | needs team decision |

## Synthetic generator

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| GEN-01 | `synthetic` | controlled generator in `datasets/synthetic/`, registered as a dataset; parameters varied one at a time | | todo | | owner splits it into sub-items |

## Input transforms

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| INP-01 | `identity` | returns the graph unchanged | LP | in review | | DELOS reference pipeline |
| INP-02 | `last_snapshot` | keeps only the last snapshot (static baselines) | HM | in progress | [#7](https://github.com/LucasPoncet/dygssl-bench/pull/7) | split-first pipeline in [#6](https://github.com/LucasPoncet/dygssl-bench/pull/6) |
| INP-03 | `aggregated_snapshot` | merges all snapshots (static baselines) | HM | in progress | [#7](https://github.com/LucasPoncet/dygssl-bench/pull/7) | binary edges and active means by default |
| INP-04 | `temporal_shuffle` | control: destroys temporal order | HM | in progress | [#7](https://github.com/LucasPoncet/dygssl-bench/pull/7) | training period only |
| INP-05 | `context_window` | keeps the last `k` snapshots | HM | in progress | [#7](https://github.com/LucasPoncet/dygssl-bench/pull/7) | training suffix, not a rolling inference window |

## Backbones

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| BCK-01 | `feature_only_mlp` | ignores edges | | todo | |  |
| BCK-02 | `per_snapshot_gcn` | static GNN applied to each snapshot independently | LP | in review | | DELOS reference pipeline |
| BCK-03 | shared dynamic backbone(s) | dynamic backbone(s) shared across methods (to decide, A18) | | blocked | | needs team decision |
| BCK-04 | `delos` | inner encoder + DELOS predictor; outputs the t+1 forecast (or the encoder latents) | LP | in review | | DELOS reference pipeline |
| BCK-05 | `stdgl` | STDGL shift + consistency encoders; outputs shift (STDGL-s), consistency or both | JB | in progress | | native encoder of SSL-15 |
| BCK-06 | `mask_dgnn` | MaskDGNN linear GCN + frequency-enhancing layer over time | YL | in progress | | native encoder of SSL-11 |
| BCK-07 | `cldg_plus_plus` | CLDG++ local + global encoders: two `per_snapshot_gcn` with separate weights | YF | in progress | | native encoder of SSL-20 |
| BCK-08 | `dgcn` | DGCN weight-evolving GCN across snapshots | HM | done | [#5](https://github.com/LucasPoncet/dygssl-bench/pull/5) | native encoder of SSL-21; matrix LSTM trained end to end (paper), not per-snapshot retraining (reference code) |
| BCK-09 | `grace` | GRACE two-layer GCN applied independently to each snapshot | HM | in progress | [#8](https://github.com/LucasPoncet/dygssl-bench/pull/8) | native encoder of SSL-01 |

## SSL objectives

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| SSL-01 | `grace` | GRACE (static); contrastive; static | HM | in progress | [#8](https://github.com/LucasPoncet/dygssl-bench/pull/8) | BCK-09 on INP-02 or INP-03 |
| SSL-02 | `graph_mae` | GraphMAE (static); generative; static | | todo | |  |
| SSL-03 | `bgrl` | BGRL (static); non_contrastive; static | | todo | |  |
| SSL-04 | `node_jepa` | NodeJEPA (static); jepa; static | | todo | |  |
| SSL-05 | `patch_jepa` | PatchJEPA (static); jepa; static | | todo | |  |
| SSL-06 | `dysubc` | DySubC (arXiv 2021); contrastive; continuous_time | | todo | |  |
| SSL-07 | `ddgcl` | DDGCL (CIKM 2021); contrastive; continuous_time | YF | todo | |  |
| SSL-08 | `cldg` | CLDG (ICDE 2023); contrastive; continuous_time | YF | in progress | | local loss only; a timespan view is merged into one snapshot |
| SSL-09 | `idol` | IDOL (KDD 2024); contrastive; both | YF | todo | |  |
| SSL-10 | `dyg2vec` | DyG2Vec (TMLR 2024); non_contrastive; continuous_time | YF | todo | |  |
| SSL-11 | `mask_dgnn` | MaskDGNN (IJCAI 2025); generative; discrete_time | YF | in progress | |  |
| SSL-12 | `sg_jepa` | SG-JEPA (2026); jepa; discrete_time | | todo | |  |
| SSL-13 | `dyg_wm` | DyG-WM (arXiv 2026); jepa; discrete_time | | todo | |  |
| SSL-14 | `pt_dgnn` | PT-DGNN (Neurocomputing 2022); generative; continuous_time | | todo | | optional, later |
| SSL-15 | `stdgl` | STDGL (WSDM 2024); contrastive; discrete_time; backbone `stdgl` only | JB | in progress | | no reference code; ported from the paper |
| SSL-16 | `s2t` | S2T (TNNLS 2024); contrastive; continuous_time | | todo | | optional, later |
| SSL-17 | `dvgmae` | DVGMAE (TNNLS 2025); generative | | todo | | optional, later |
| SSL-18 | `world_as_graph` | World-as-Graph (2026); jepa | | todo | | optional, later |
| SSL-19 | `delos` | DELOS (OPIS team, in preparation); jepa; discrete_time; backbone `delos` only | LP | in review | | DELOS reference pipeline |
| SSL-20 | `cldg_plus_plus` | CLDG++ (Neural Networks 2026); contrastive; continuous_time; backbone `cldg_plus_plus` only | YF | in progress | | extension of SSL-08; backbone `cldg_plus_plus` only |
| SSL-21 | `dgcn` | DGCN (IEEE TCYB 2023); contrastive; discrete_time; backbone `dgcn` only | HM | done | [#5](https://github.com/LucasPoncet/dygssl-bench/pull/5) | DGI on each snapshot; follows the paper where the released code differs (Dice on, LSTM) |

## Downstream tasks

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| TSK-01 | `node_classification` | dynamic: label at `t+1`; subsets `label_switch`, `active_node`, `inactive_seen_node`, `unseen_node` | LP | in review | | DELOS reference pipeline |
| TSK-02 | `link_prediction` | will edge `(i, j)` exist at `t+1`; negative sampling `random | historical | inductive` | | todo | |  |
| TSK-03 | `forecasting` | future `node_values` | | todo | | depends on DAT-09 (forecasting datasets) |

## Readout heads

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| RDH-01 | `linear` | linear readout | LP | in review | | DELOS reference pipeline |
| RDH-02 | `mlp` | MLP readout | | todo | |  |

## Heuristics

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| HEU-01 | `copy_last_label` | node classification; the persistence floor | LP | in review | | DELOS reference pipeline |
| HEU-02 | `edgebank` | link prediction | | todo | |  |
| HEU-03 | `last_value` | forecasting | | todo | |  |

## Metrics

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| MET-01 | `accuracy` | classification | | todo | |  |
| MET-02 | `macro_f1` | classification | | todo | |  |
| MET-03 | `auroc` | classification | LP | in review | | DELOS reference pipeline |
| MET-04 | `auprc` | classification | LP | in review | | DELOS reference pipeline |
| MET-05 | `mae` | regression | | todo | |  |
| MET-06 | `rmse` | regression | | todo | |  |

## Diagnostics

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| DIA-01 | `rankme` | effective rank (Garrido et al. 2023) | LP | in review | | DELOS reference pipeline |
| DIA-02 | `lidar` | LiDAR (Thilak et al., ICLR 2024) | | todo | |  |
| DIA-03 | `temporal_smoothness` | temporal smoothness of embeddings (definition to decide) | | blocked | | needs team decision |

## Augmentations

| ID | Item | Description | Owner | Status | PR | Notes |
|---|---|---|---|---|---|---|
| AUG-01 | `activeness_edge_masking` | MaskDGNN: masks edges between low-activeness nodes | YF | in progress | | view of SSL-11 |
| AUG-02 | `edge_dropping` | independently drop edges | HM | in progress | [#8](https://github.com/LucasPoncet/dygssl-bench/pull/8) | view of SSL-01 |
| AUG-03 | `feature_masking` | mask feature dimensions across nodes | HM | in progress | [#8](https://github.com/LucasPoncet/dygssl-bench/pull/8) | view of SSL-01 |

Add further augmentation rows (prefix `AUG-`) as SSL objectives need them.
