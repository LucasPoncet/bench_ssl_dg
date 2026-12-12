"""GRACE: contrast the same node in two corrupted views of a static graph.

Zhu et al., "Deep Graph Contrastive Representation Learning", ICML GRL+ Workshop 2020,
https://arxiv.org/abs/2006.04131v2, Eqs. 1-4 and Algorithm 1. Reference implementation:
https://github.com/CRIPAC-DIG/GRACE/tree/b3b5ac3fcbaabbb50e8bd69a075b46cd82a50378
(`model.py`, `train.py`, `config.yaml`). Both directions use every other node in both views
as negatives. Blocking changes only the number of anchors processed at once, never the keys.

Deviations from the paper:
    - SSL uses one static view of each period. Only active nodes are contrasted: absent global
      node IDs are padding, not additional negatives. For a multi-snapshot input (e.g. the
      contract test), average independent static losses without cross-time pairs.
    - The shared loop uses AdamW (default weight decay 0.01), gradient clipping and validation
      early stopping instead of fixed-epoch Adam (weight decay 1e-5). Downstream probing is
      chronological and per snapshot rather than a random node split. These choices keep the
      benchmark protocol common across methods.
    - As in the released model, the projection layers use nn.Linear's default initialization,
      not the Glorot initialization stated for all layers in the paper.

Deviations from the reference code:
    - Use the supplied generator for reproducibility and the dataset's features as provided,
      not the citation datasets' row normalization (MOOC features are interaction statistics).
    - Use the Cora configuration as a starting point, not tuned MOOC hyperparameters. For Cora
      the reference learning rate agrees with the paper's prose, not Table 4.
    - Minimize the same negative log probability by stable cross-entropy over both views, and
      recompute blocked logits in backward so autograd need not retain all pairwise scores.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from dygssl.augmentations.edge_dropping import EdgeDropping
from dygssl.augmentations.feature_masking import FeatureMasking
from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import SSL_OBJECTIVE_REGISTRY
from dygssl.ssl_objectives.protocol import SSLLossOutput, SSLMethodTaxonomy


@SSL_OBJECTIVE_REGISTRY.register("grace")
class GraceObjective(nn.Module):
    """Symmetric node-level GRACE loss with a shared two-layer projection head.

    Args:
        embedding_dim: Width of the encoder output and projection output.
        projection_hidden_dim: Width of the projection head's ELU layer.
        temperature: Positive cosine similarity temperature.
        drop_edge_rate_1: Edge removal probability for the first view.
        drop_edge_rate_2: Edge removal probability for the second view.
        drop_feature_rate_1: Feature masking probability for the first view.
        drop_feature_rate_2: Feature masking probability for the second view.
        batch_size: Anchors per block, or zero for all anchors at once.

    Raises:
        ValueError: If the temperature, batch size or a corruption rate is invalid.
    """

    taxonomy = SSLMethodTaxonomy(
        family="contrastive",
        native_graph_type="static",
        view_or_target_construction="two independent edge drops and feature-column masks",
        collapse_prevention="all other nodes in both views as negatives",
        paper="Zhu et al., Deep Graph Contrastive Representation Learning, ICML GRL+ 2020",
    )
    compatible_backbones = ("grace",)

    def __init__(
        self,
        embedding_dim: int,
        projection_hidden_dim: int = 128,
        temperature: float = 0.4,
        drop_edge_rate_1: float = 0.2,
        drop_edge_rate_2: float = 0.4,
        drop_feature_rate_1: float = 0.3,
        drop_feature_rate_2: float = 0.4,
        batch_size: int = 0,
    ) -> None:
        """Create the two corruptions per view and the shared projection head."""
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive.")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 0:
            raise ValueError("batch_size must be a non-negative integer.")
        self.temperature = temperature
        self.batch_size = batch_size
        self.drop_first = EdgeDropping(drop_edge_rate_1)
        self.drop_second = EdgeDropping(drop_edge_rate_2)
        self.mask_first = FeatureMasking(drop_feature_rate_1)
        self.mask_second = FeatureMasking(drop_feature_rate_2)
        self.projection_head = nn.Sequential(
            nn.Linear(embedding_dim, projection_hidden_dim),
            nn.ELU(),
            nn.Linear(projection_hidden_dim, embedding_dim),
        )

    def compute_loss(
        self, backbone: DynamicGraphBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> SSLLossOutput:
        """Draw both edge masks then both feature masks, as in the reference training step.

        Args:
            backbone: Shared GRACE encoder.
            graph: Static training or validation input.
            generator: Source of all view randomness.

        Returns:
            The scalar float loss and number of active nodes contrasted.
        """
        first = self.drop_first(graph, generator)
        second = self.drop_second(graph, generator)
        first_embeddings = backbone(self.mask_first(first, generator))
        second_embeddings = backbone(self.mask_second(second, generator))
        losses = []
        num_nodes = 0
        for index, snapshot in enumerate(graph.snapshots):
            active = snapshot.active_node_mask
            first_nodes = first_embeddings[index][active]
            if not first_nodes.shape[0]:
                continue
            num_nodes += first_nodes.shape[0]
            projections = self.projection_head(
                torch.cat([first_nodes, second_embeddings[index][active]])
            )
            losses.append(self._contrast(projections))
        loss = torch.stack(losses).mean() if losses else first_embeddings.sum() * 0.0
        return SSLLossOutput(loss, {"num_contrasted_nodes": float(num_nodes)})

    def after_optimizer_step(self, backbone: DynamicGraphBackbone) -> None:
        """Do nothing: GRACE has no target network."""

    def _contrast(self, projections: Tensor) -> Tensor:
        """Compute the scalar float loss from both stacked views [2 * N, D]."""
        embeddings = functional.normalize(projections, dim=1)
        indices = torch.arange(len(embeddings), device=embeddings.device)
        if not self.batch_size or self.batch_size >= len(embeddings):
            return self._block_loss(embeddings, indices) / len(embeddings)
        losses = [
            checkpoint(
                self._block_loss, embeddings, anchors, use_reentrant=False, preserve_rng_state=False
            )
            for anchors in indices.split(self.batch_size)
        ]
        return torch.stack(losses).sum() / len(embeddings)

    def _block_loss(self, embeddings: Tensor, anchors: Tensor) -> Tensor:
        """Sum losses for long anchor indices [B] against all float embeddings [2 * N, D]."""
        logits = embeddings[anchors] @ embeddings.T / self.temperature
        # Exclude only the anchor itself. Its positive is N rows away in the other view.
        logits[torch.arange(len(anchors), device=anchors.device), anchors] = -torch.inf
        positives = (anchors + len(embeddings) // 2) % len(embeddings)
        return functional.cross_entropy(logits, positives, reduction="sum")
