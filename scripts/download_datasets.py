"""Download the raw files of every real dataset into DATA_ROOT."""


def download_datasets() -> None:
    """Download the raw files of every real dataset into DATA_ROOT.

    Raises:
        NotImplementedError: Always, until the script is implemented (task board DAT-01..08).
    """
    raise NotImplementedError(
        "For each dataset name given on the command line, fetch its raw files into "
        "DATA_ROOT/<name>/ and document the source URL and licence in data/README.md."
    )


if __name__ == "__main__":
    download_datasets()
