"""Label subsampling for the low-label regime: keep a fraction of the training examples."""

import torch

from dygssl.tasks.task_examples import TaskExamples


def subsample_training_examples(
    train_examples: TaskExamples, label_fraction: float, generator: torch.Generator
) -> TaskExamples:
    """Keep a uniformly random fraction of the training examples (not stratified by class).

    Args:
        train_examples: Training examples of one task.
        label_fraction: Fraction to keep, in (0, 1]; 1 returns the examples unchanged.
        generator: Source of the draw.

    Returns:
        A new TaskExamples with max(1, round(label_fraction * num_examples)) examples.
    """
    num_examples = train_examples.targets.shape[0]
    if label_fraction >= 1 or num_examples == 0:
        return train_examples
    num_kept = max(1, round(label_fraction * num_examples))
    kept = torch.randperm(num_examples, generator=generator)[:num_kept].sort().values
    kept = kept.to(train_examples.targets.device)
    return select_examples(train_examples, kept)


def select_examples(examples: TaskExamples, kept: torch.Tensor) -> TaskExamples:
    """Return the examples at positions `kept` (long tensor of shape [num_kept])."""
    return TaskExamples(
        snapshot_indices=examples.snapshot_indices[kept],
        node_indices=examples.node_indices[kept],
        targets=examples.targets[kept],
        subset_masks={name: mask[kept] for name, mask in examples.subset_masks.items()},
    )
