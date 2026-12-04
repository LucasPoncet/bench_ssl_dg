# synthetic

## Role in the pipeline
Controlled generator of dynamic graphs whose properties (e.g. label persistence, feature signal, structural signal, node turnover) are varied one at a time. It registers as the `synthetic` dataset in `DATASET_REGISTRY` and therefore follows the `DynamicGraphDataset` contract of `../README.md`; it is the first pipeline step, like any dataset.

## Contract
None.

## What goes here / what does not
Goes here:
- The generator modules, and one `synthetic.py`-style registered entry point.

Does not go here:
- Real datasets (`../`).

## How to add one
Task board row GEN-01; its owner splits it into sub-items. Generator parameters go in `configs/dataset/synthetic.yaml`.
