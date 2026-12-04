# tests/contracts

## Role in the pipeline
One `test_<type>_contract.py` per plug-in type. Each test is parametrised over the registry's names, so a new component is tested automatically; an empty registry gives one skipped test ("No <component> registered yet"). Helpers: `registry_parametrization.py`, `graph_assertions.py`.

## Contract
None.

## What goes here / what does not
Goes here:
- Checks of the Protocol contracts (shapes, dtypes, invariants, causality, determinism).

Does not go here:
- Tests of one specific component (put them in `unit/`).

## How to add one
Do not edit a contract test to make a component pass: changing a contract is a team decision.

Construction rules (how the tests instantiate components): `cls()` for datasets, input transforms, augmentations, tasks, heuristics, metrics and diagnostics; `cls(num_features=...)` for backbones; `cls(embedding_dim=...)` for SSL objectives; `cls(input_dim=..., output_dim=...)` for readout heads. All other constructor parameters need defaults.
