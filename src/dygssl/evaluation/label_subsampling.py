"""Label subsampling for the low-label regime: keep a fraction of the training examples."""

import torch

from dygssl.tasks.task_examples import TaskExamples


def subsample_training_examples(
    train_examples: TaskExamples, label_fraction: float, generator: torch.Generator
) -> TaskExamples:
    """Keep a random fraction of the training examples.

    Args:
        train_examples: Training examples of one task.
        label_fraction: Fraction to keep, in (0, 1]; 1 returns the examples unchanged.
        generator: Source of all randomness.

    Returns:
        A new TaskExamples with the kept examples (and the matching subset_masks rows).

    Raises:
        NotImplementedError: Always, until subsampling is implemented (task board INF-06).
    """
    raise NotImplementedError(
        "Draw round(label_fraction * num_examples) indices with torch.randperm(generator=...); "
        "decide whether to stratify by class; index every tensor of TaskExamples with them."
    )
