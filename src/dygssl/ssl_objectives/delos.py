"""DELOS objective: predict masked node histories and the next snapshot in latent space (JEPA).

DELOS (OPIS team, in preparation; repository `delos`, Yelizaveta), `jepa_ema` arm: an online
encoder + predictor regress the latents of an EMA copy of the encoder. Reference code:
`src/train/jepa.py` (`train_jepa_epoch`, `EMAEncoder`) and `src/delos_predictor.py`
(`compute_graph_jepa_loss`).

Deviations from the DELOS repository:
    - Windows are drawn by `compute_loss` from the whole training graph (encoded once per step)
      with the given generator, instead of by a shuffled DataLoader.
    - The masked nodes are drawn with the given generator, not the global RNG (invariant A.5.3).
    - Not ported (all off in `jepa_ema`): edge loss, VICReg, SIGReg, context masking, target
      LayerNorm, change weighting, horizon normalisation, community masking, cosine EMA schedule.
"""

import copy

import torch
from torch import Tensor, nn

from dygssl.backbones.delos import DelosBackbone, slice_windows
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import SSL_OBJECTIVE_REGISTRY
from dygssl.ssl_objectives.protocol import SSLLossOutput, SSLMethodTaxonomy


@SSL_OBJECTIVE_REGISTRY.register("delos")
class DelosObjective(nn.Module):
    """Masked-history + future latent MSE against an EMA target encoder.

    The EMA target is a copy of `backbone.encoder`, created at the first `compute_loss` call.

    Args:
        embedding_dim: Unused (the predictor lives in the backbone); kept for the construction
            rule shared by all objectives.
        num_masked_nodes: Nodes whose history (t >= 1) is hidden in each step.
        windows_per_step: Windows per loss computation (her batch size).
        ema_momentum: Momentum m of the EMA target: target <- m * target + (1 - m) * online.
    """

    taxonomy = SSLMethodTaxonomy(
        family="jepa",
        native_graph_type="discrete_time",
        view_or_target_construction=(
            "masked node histories and the next snapshot of a window, predicted in latent space"
        ),
        collapse_prevention="EMA target encoder + predictor",
        paper="DELOS (OPIS team, in preparation)",
    )
    compatible_backbones = ("delos",)

    def __init__(
        self,
        embedding_dim: int,
        num_masked_nodes: int = 10,
        windows_per_step: int = 8,
        ema_momentum: float = 0.996,
    ) -> None:
        """Store the settings; the target encoder is created lazily."""
        super().__init__()
        self.num_masked_nodes = num_masked_nodes
        self.windows_per_step = windows_per_step
        self.ema_momentum = ema_momentum
        self.target_encoder: nn.Module | None = None

    def compute_loss(
        self, backbone: DelosBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> SSLLossOutput:
        """Compute the JEPA loss on `windows_per_step` random windows of `graph`.

        Args:
            backbone: The DELOS backbone being trained (encoder + predictor).
            graph: Training-period graph (or validation windows, for model selection).
            generator: Source of the window and masked-node draws.

        Returns:
            The loss and its two terms.
        """
        history_size = backbone.predictor.history_size
        window_length = history_size + backbone.predictor.num_preds
        window_starts = sample_window_starts(
            len(graph.snapshots), window_length, self.windows_per_step, generator
        )
        window_indices = window_starts.unsqueeze(1) + torch.arange(window_length)
        history_windows = slice_windows(graph, window_indices[:, :history_size])
        masked_nodes = sample_masked_nodes(history_windows, self.num_masked_nodes, generator)
        online_latents = backbone.encoder(graph)
        predictions = backbone.predictor(
            online_latents[window_indices[:, :history_size]], history_windows, masked_nodes
        )
        target_latents = self.encode_target(backbone, graph)[window_indices]
        squared_errors = (predictions - target_latents).pow(2).mean(dim=-1)
        is_active = torch.stack(
            [
                torch.stack([graph.snapshots[i].active_node_mask for i in row])
                for row in window_indices.tolist()
            ]
        )
        is_masked_history = torch.zeros_like(is_active)
        is_masked_history[:, 1:history_size, masked_nodes] = True
        is_future = torch.zeros_like(is_active)
        is_future[:, history_size:] = True
        loss_masked_history = masked_mean(squared_errors, is_masked_history & is_active)
        loss_future = masked_mean(squared_errors, is_future & is_active)
        return SSLLossOutput(
            loss=loss_masked_history + loss_future,
            logged_values={
                "loss_masked_history": loss_masked_history.item(),
                "loss_future": loss_future.item(),
            },
        )

    @torch.no_grad()
    def encode_target(self, backbone: DelosBackbone, graph: DynamicGraph) -> Tensor:
        """Encode `graph` with the EMA target, creating it from the online encoder if needed.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, D], without gradient.
        """
        if self.target_encoder is None:
            self.target_encoder = copy.deepcopy(backbone.encoder).requires_grad_(False)
        return self.target_encoder(graph)

    @torch.no_grad()
    def after_optimizer_step(self, backbone: DelosBackbone) -> None:
        """Move the EMA target toward the online encoder: target <- m * target + (1 - m) * online.

        Args:
            backbone: The DELOS backbone just updated by the optimizer.
        """
        if self.target_encoder is None:
            return
        for target_parameter, online_parameter in zip(
            self.target_encoder.parameters(), backbone.encoder.parameters(), strict=True
        ):
            target_parameter.lerp_(online_parameter, 1.0 - self.ema_momentum)


def sample_window_starts(
    num_snapshots: int, window_length: int, num_windows: int, generator: torch.Generator
) -> Tensor:
    """Draw `num_windows` window start indices uniformly (with replacement).

    Returns:
        Long tensor of shape [num_windows].

    Raises:
        ValueError: If the graph is shorter than one window.
    """
    num_starts = num_snapshots - window_length + 1
    if num_starts < 1:
        raise ValueError(f"{num_snapshots} snapshots cannot hold a window of {window_length}.")
    return torch.randint(num_starts, (num_windows,), generator=generator)


def sample_masked_nodes(
    history_windows: list[DynamicGraph], num_masked_nodes: int, generator: torch.Generator
) -> Tensor:
    """Draw nodes to mask among those active at the first step of every window (shared mask).

    Returns:
        Long tensor of shape [min(num_masked_nodes, num_candidates)], on the graph's device.
    """
    first_step_active = torch.stack(
        [window.snapshots[0].active_node_mask for window in history_windows]
    )
    candidates = first_step_active.all(dim=0).nonzero().squeeze(1)
    order = torch.randperm(candidates.numel(), generator=generator)
    return candidates[order[:num_masked_nodes].to(candidates.device)]


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """Mean of `values` over the True entries of `mask` (0 if there are none)."""
    return (values * mask).sum() / mask.sum().clamp(min=1)
