# Porting a method into DyGSSL-Bench: the DELOS example

DELOS (Yelizaveta's JEPA on discrete-time graphs) is the first method ported end to end. Use it as
the template. The decisions behind it are in [delos_pipeline_plan.md](delos_pipeline_plan.md).

## 1. Split the method into plug-ins

Read the reference code and sort every piece into one of the ten plug-in types
([architecture.md](architecture.md), section 4). For DELOS:

| Piece of the reference code | Plug-in | File |
|---|---|---|
| GCN encoder applied to each snapshot | backbone | `backbones/per_snapshot_gcn.py` |
| Encoder + predictor, forecasting t + 1 | backbone | `backbones/delos.py`, `backbones/delos_predictor.py` |
| Masked-history + future latent loss, EMA target | SSL objective | `ssl_objectives/delos.py` |
| MOOC loading, 30 bins, dropout labels | dataset | `datasets/mooc.py` |
| Train / val / test windows (70 / 10 / 20) | split config | `configs/split/fractions_70_10_20.yaml` |
| Probe on dropout | task + readout head + metrics | `node_classification`, `linear`, `auroc`, `auprc` |

Rule of thumb: whatever produces the embeddings that get evaluated is the **backbone**; whatever
only exists to compute the training loss (target encoder, heads, masking) is the **objective**.

## 2. Decide what the benchmark evaluates

The benchmark probes `backbone(graph)`. If the method's useful output is not the plain encoder
(DELOS: the predictor's forecast), put that output in the backbone and keep the plain encoder as
an option (`output: encoder`), so both are evaluated from one checkpoint. When the objective needs
a specific backbone (DELOS needs `backbone.predictor`), list it in `compatible_backbones`.

## 3. Respect the invariants while porting

- **Causality**: row t of the embeddings uses snapshots ≤ t only. DELOS pads the first windows by
  repeating snapshot 0, and future steps reuse the last observed structure.
- **No leakage**: pretraining gets `graph.up_to(last training snapshot)`. Early stopping uses the
  validation snapshots (with a few training snapshots before them as context), never test.
- **Explicit randomness**: replace every global-RNG call of the reference code (`torch.randperm`,
  DataLoader shuffling) by draws from the `generator` argument.

## 4. Write down the deviations

Every difference from the reference code goes under `Deviations from the ...:` in the module
docstring (see the three DELOS files). If a reference option is off in the configuration you
port, say "not ported" instead of implementing it.

## 5. Test in blocks

One block at a time, each closed by its tests: contract tests (automatic once registered) plus a
few unit tests of what is specific to the method (`tests/unit/backbones/test_delos_backbone.py` and
`tests/unit/ssl_objectives/test_delos_objective.py`: masked latents are
never read, the EMA step is exact, the same seed gives the same loss). Then run the smoke test of
[delos_pipeline_plan.md](delos_pipeline_plan.md) ("How to run") before the full run on a cluster.
