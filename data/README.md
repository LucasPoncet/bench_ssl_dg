# data

## Role in the pipeline
Default `DATA_ROOT`. Each dataset reads its files from `DATA_ROOT/<registry name>/`, filled by `scripts/download_datasets.py`. Contents are git-ignored (A11); set `DATA_ROOT` to scratch on clusters.

```
data/
├── reddit/
├── wikipedia/
├── mooc/
├── nyc_taxi/
├── bts_flights/
├── music/
├── dblp_s/
└── gossipcop/
```

## Contract
None.

## What goes here / what does not
Goes here:
- Raw and processed dataset files, one folder per dataset.

Does not go here:
- Anything committed except this README.

## How to add one
Add the dataset's download to `scripts/download_datasets.py` and document its source and licence in the dataset's module docstring.
