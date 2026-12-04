"""Print the Python, PyTorch, CUDA and PyG setup and the active data and run roots."""

import os
import platform
import sys

import torch
import torch_geometric


def print_environment() -> None:
    """Print versions, CUDA availability, GPU names, DATA_ROOT and RUNS_ROOT."""
    print(f"Python:              {platform.python_version()} ({sys.executable})")
    print(f"torch:               {torch.__version__}")
    print(f"torch CUDA build:    {torch.version.cuda or 'none (CPU build)'}")
    print(f"CUDA available:      {torch.cuda.is_available()}")
    gpu_names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    print(f"GPU(s):              {', '.join(gpu_names) if gpu_names else 'none'}")
    print(f"torch_geometric:     {torch_geometric.__version__}")
    print(f"DATA_ROOT:           {os.environ.get('DATA_ROOT', 'data (default)')}")
    print(f"RUNS_ROOT:           {os.environ.get('RUNS_ROOT', 'runs (default)')}")


if __name__ == "__main__":
    print_environment()
    sys.exit(0)
