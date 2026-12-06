"""Download the raw files of the given datasets into DATA_ROOT/<dataset>/.

Usage: uv run python scripts/download_datasets.py mooc
"""

import argparse
import os
import urllib.request
from pathlib import Path

DATASET_URLS = {
    # JODIE release (Kumar et al., KDD 2019); see src/dygssl/datasets/mooc.py.
    "mooc": "http://snap.stanford.edu/jodie/mooc.csv",
}


def download_dataset(dataset_name: str, data_root: Path) -> Path:
    """Download one dataset's raw file, unless it is already there.

    Args:
        dataset_name: A key of DATASET_URLS.
        data_root: Root data folder (DATA_ROOT).

    Returns:
        Path of the downloaded file.
    """
    url = DATASET_URLS[dataset_name]
    target_path = data_root / dataset_name / url.rsplit("/", 1)[-1]
    if target_path.exists():
        print(f"{target_path} already exists, skipping.")
        return target_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {target_path}")
    urllib.request.urlretrieve(url, target_path)
    return target_path


def main() -> None:
    """Parse dataset names from the command line and download each one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_names", nargs="+", choices=sorted(DATASET_URLS))
    arguments = parser.parse_args()
    data_root = Path(os.environ.get("DATA_ROOT", "data"))
    for dataset_name in arguments.dataset_names:
        download_dataset(dataset_name, data_root)


if __name__ == "__main__":
    main()
