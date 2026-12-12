"""GRACE masking features (Zhu et al., 2020, Eq. 4, https://arxiv.org/abs/2006.04131).

Reference: https://github.com/CRIPAC-DIG/GRACE/blob/b3b5ac3/model.py (`drop_feature`).
The explicit generator replaces the global RNG for reproducibility.
"""

from dataclasses import replace

import torch

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import AUGMENTATION_REGISTRY


@AUGMENTATION_REGISTRY.register("feature_masking")
class FeatureMasking:
    """Zero feature columns shared by all nodes, without rescaling other columns.

    Args:
        mask_rate: Probability of masking a feature dimension.

    Raises:
        ValueError: If the probability is outside [0, 1].
    """

    def __init__(self, mask_rate: float = 0.3) -> None:
        """Set the masking probability."""
        if not 0 <= mask_rate <= 1:
            raise ValueError("mask_rate must be in [0, 1].")
        self.mask_rate = mask_rate

    def __call__(self, graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
        """Use a fresh feature mask for each snapshot."""
        snapshots = []
        for snapshot in graph.snapshots:
            features = snapshot.node_features
            draws = torch.rand(graph.num_features, generator=generator, device=generator.device)
            masked = (draws < self.mask_rate).to(features.device)
            snapshots.append(replace(snapshot, node_features=features.masked_fill(masked, 0)))
        return replace(graph, snapshots=snapshots)
