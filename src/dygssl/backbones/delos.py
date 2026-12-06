"""DELOS backbone: an inner encoder followed by the DELOS predictor's one-step forecast.

DELOS (OPIS team, in preparation; repository `delos`, Yelizaveta). Row t of the output is the
predictor's forecast latent for snapshot t + 1, computed from the window of the H snapshots ending
at t with no node masked: her `jepa` probe column. With `output="encoder"` the backbone returns the
inner encoder's latents instead: her `encoder_last` column, from the same checkpoint.

Deviations from the DELOS repository:
    - For t < H - 1 the window is padded by repeating snapshot 0 (DELOS has no window there).
"""

from dataclasses import replace

import torch
from torch import Tensor, nn

from dygssl.backbones.delos_predictor import DelosPredictor
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import BACKBONE_REGISTRY

BACKBONE_OUTPUTS = ("forecast", "encoder")


@BACKBONE_REGISTRY.register("delos")
class DelosBackbone(nn.Module):
    """Inner encoder (any registered backbone) + DELOS predictor.

    Causal: the forecast at row t only uses snapshots <= t.

    Args:
        num_features: Number of node features.
        encoder: BACKBONE_REGISTRY name of the inner encoder, built with its default settings.
        output: "forecast" (predictor) or "encoder" (inner encoder latents).
        history_size: Number H of snapshots per window.
        num_preds: Number P of future snapshots the predictor is trained to forecast.
        depth: Predictor depth.
        heads: Predictor attention heads.
        mlp_dim: Predictor MLP width.
        dropout: Predictor dropout.
        window_batch_size: Windows processed together in `forward` (memory knob only).

    Raises:
        ValueError: If `output` is not one of BACKBONE_OUTPUTS.
    """

    def __init__(
        self,
        num_features: int,
        encoder: str = "per_snapshot_gcn",
        output: str = "forecast",
        history_size: int = 3,
        num_preds: int = 1,
        depth: int = 4,
        heads: int = 4,
        mlp_dim: int = 512,
        dropout: float = 0.1,
        window_batch_size: int = 8,
    ) -> None:
        """Build the inner encoder and the predictor."""
        super().__init__()
        if output not in BACKBONE_OUTPUTS:
            raise ValueError(f"output must be one of {BACKBONE_OUTPUTS}, got '{output}'.")
        self.output = output
        self.window_batch_size = window_batch_size
        self.encoder = BACKBONE_REGISTRY.get(encoder)(num_features=num_features)
        self.embedding_dim = self.encoder.embedding_dim
        self.predictor = DelosPredictor(
            self.embedding_dim, history_size, num_preds, depth, heads, mlp_dim, dropout
        )

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Return the forecast latents (or the encoder latents) at every snapshot.

        Args:
            graph: Input dynamic graph.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        node_latents = self.encoder(graph)
        if self.output == "encoder":
            return node_latents
        history_size = self.predictor.history_size
        no_masked_nodes = torch.empty(0, dtype=torch.long, device=node_latents.device)
        forecasts = []
        for last_indices in torch.arange(len(graph.snapshots)).split(self.window_batch_size):
            history_indices = history_snapshot_indices(last_indices, history_size)
            predictions = self.predictor(
                node_latents[history_indices],
                slice_windows(graph, history_indices),
                no_masked_nodes,
            )
            forecasts.append(predictions[:, history_size])
        return torch.cat(forecasts)


def history_snapshot_indices(last_indices: Tensor, history_size: int) -> Tensor:
    """Snapshot indices of the windows ending at `last_indices`, clamped at snapshot 0.

    Args:
        last_indices: Long tensor of shape [num_windows].
        history_size: Number H of snapshots per window.

    Returns:
        Long tensor of shape [num_windows, H].
    """
    offsets = torch.arange(history_size) - history_size + 1
    return (last_indices.unsqueeze(1) + offsets).clamp(min=0)


def slice_windows(graph: DynamicGraph, snapshot_indices: Tensor) -> list[DynamicGraph]:
    """Return one DynamicGraph per row of `snapshot_indices`.

    Args:
        graph: Full dynamic graph.
        snapshot_indices: Long tensor of shape [num_windows, window_length].

    Returns:
        A list of num_windows graphs of window_length snapshots each.
    """
    return [
        replace(graph, snapshots=[graph.snapshots[index] for index in row])
        for row in snapshot_indices.tolist()
    ]
