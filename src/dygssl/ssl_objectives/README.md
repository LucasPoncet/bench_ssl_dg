# ssl_objectives

## Role in the pipeline
The benchmarked SSL methods. Each computes a label-free loss for a backbone on the training-period graph; called by `training/pretraining_loop.py` from `scripts/pretrain_ssl.py`.

## Contract
Protocol: `SSLObjective` in `protocol.py`; registry: `SSL_OBJECTIVE_REGISTRY` in `src/dygssl/registry.py`.

```python
class SSLObjective(Protocol):  # implementations subclass torch.nn.Module
    taxonomy: SSLMethodTaxonomy
    compatible_backbones: tuple[str, ...] | None

    def compute_loss(
        self, backbone: DynamicGraphBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> SSLLossOutput: ...
    def after_optimizer_step(self, backbone: DynamicGraphBackbone) -> None: ...
```

Invariants:
- Finite scalar loss that requires grad; gradients reach the backbone's parameters.
- `taxonomy` filled (family, native graph type, view/target construction, collapse prevention, paper).
- Owns its projection heads, predictors and target encoders; takes the backbone as argument (A18).
- Sees only training-period snapshots (A.5.2, A19).
- Paired only with the backbones in `compatible_backbones` (`None` = any); `scripts/pretrain_ssl.py` refuses other pairs.
- The module docstring cites the paper, links the reference code, and lists `Deviations from the paper:`.

Construction rule used by the contract test: `cls(embedding_dim=backbone.embedding_dim)`, paired with every compatible registered backbone.

## What goes here / what does not
Goes here:
- One file per method (`cldg.py`, `mask_dgnn.py`, ...), with its heads and losses.

Does not go here:
- The method's encoder (register it in `backbones/`).
- Shared augmentations (`augmentations/`).
- The untrained-encoder control `ssl_objective=none` (D.3): it has no loss, so it is handled by `scripts/pretrain_ssl.py`, not registered here.

## How to add one
1. Claim it in `docs/task_board.md` (see `docs/contributing.md`, A.8).
2. Create **one file** `src/dygssl/ssl_objectives/<name>.py`, named after the component.
3. Implement `SSLObjective` and register the class with `@SSL_OBJECTIVE_REGISTRY.register("<name>")`.
4. Import the module in `src/dygssl/ssl_objectives/__init__.py` so that registration runs.
5. Add a config file `configs/ssl_objective/<name>.yaml`.
6. Run `uv run pytest tests/contracts/test_ssl_objective_contract.py`; your component must appear (not skipped).
7. Update the component's row in `docs/task_board.md`.

## Catalog
| Registry name | Source (paper, venue, year) | Notes |
|---|---|---|
| `grace` | [GRACE](https://arxiv.org/abs/2006.04131v2) (Zhu et al., ICML GRL+ 2020) | contrastive; static; native `grace` backbone on `last_snapshot` or `aggregated_snapshot` |
| `graph_mae` | GraphMAE, static method. TODO: add citation | generative; static |
| `bgrl` | BGRL, static method. TODO: add citation | non_contrastive; static |
| `node_jepa` | NodeJEPA, static method. TODO: add citation | jepa; static |
| `patch_jepa` | PatchJEPA, static method. TODO: add citation | jepa; static |
| `dysubc` | DySubC, arXiv 2021 | contrastive; continuous_time (run on snapshots, A6) |
| `ddgcl` | DDGCL, CIKM 2021 | contrastive; continuous_time (run on snapshots, A6) |
| `cldg` | CLDG (Xu et al.), ICDE 2023 | contrastive; continuous_time (run on snapshots, A6); InfoNCE between timespan views, each merged into one static graph; any backbone |
| `cldg_plus_plus` | CLDG++ (Xu et al.), Neural Networks 2026 | contrastive; continuous_time (run on snapshots, A6); CLDG plus a graph-diffusion (PPR or heat) version of each timespan view; local-local, local-global and global-global InfoNCE; `compatible_backbones = ("cldg_plus_plus",)` |
| `idol` | IDOL, KDD 2024 | contrastive; both |
| `dyg2vec` | DyG2Vec, TMLR 2024 | non_contrastive; continuous_time (run on snapshots, A6) |
| `mask_dgnn` | MaskDGNN (He et al.), IJCAI 2025 | generative; discrete_time; edge reconstruction from the `activeness_edge_masking` view; any backbone (native: `mask_dgnn`) |
| `sg_jepa` | SG-JEPA, 2026 | jepa; discrete_time |
| `dyg_wm` | DyG-WM, arXiv 2026 | jepa; discrete_time |
| `pt_dgnn` | PT-DGNN, Neurocomputing 2022 | optional, later; generative; continuous_time |
| `stdgl` | STDGL (Liu et al.), WSDM 2024 | contrastive; discrete_time; `compatible_backbones = ("stdgl",)` |
| `s2t` | S2T, TNNLS 2024 | optional, later; contrastive; continuous_time |
| `dvgmae` | DVGMAE, TNNLS 2025 | optional, later; generative |
| `world_as_graph` | World-as-Graph, 2026 | optional, later; jepa |
| `dgcn` | DGCN (Gao et al.), IEEE TCYB 2023 | contrastive; discrete_time; DGI on each snapshot (feature-shuffled negatives, discriminator shared over time); `compatible_backbones = ("dgcn",)` |
| `delos` | DELOS (OPIS team, in preparation) | jepa; discrete_time; `compatible_backbones = ("delos",)` |

## GRACE on MOOC

Run `uv run python scripts/pretrain_ssl.py +experiment=pretrain_grace_mooc_smoke device=cpu`
for the aggregated view, or append `input_transform=last_snapshot` for the final training bin.
Use `+experiment=pretrain_grace_mooc` for the full preset. Both use the reference Cora
hyperparameters as a starting point, not a tuned MOOC configuration. The four corruption
rates are set under `ssl_objective` because each view has its own pair.

`ssl_objective.batch_size` limits the number of anchors scored at once, not the negatives.
Zero computes the full loss. Probe either checkpoint on the original chronology with
`uv run python scripts/evaluate_embeddings.py +experiment=probe_dropout pretraining_run=<folder> experiment_name=grace_mooc device=cpu`.
