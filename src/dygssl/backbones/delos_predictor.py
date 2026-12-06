"""DELOS predictor: a transformer over (time step, node) tokens of one window of snapshots.

Port of `DELOSPredictor` (`node_mask` scheme) from the DELOS repository
(`src/delos_predictor.py`). Token (t, i) attends to the same-time graph neighbours of i, to node i
at the other time steps of the window, and to itself; both tokens must be active.

Deviations from the DELOS repository:
    - Attention is PyG's `TransformerConv` on the spacetime token graph: the same scaled
      dot-product attention with one softmax per query over its allowed keys, as her sparse
      path, but with biases on the query/key/value projections.
    - Future steps reuse the last history step's edges and activity during training too (DELOS
      does this only at inference), so the predictor never sees future structure.
    - Not ported (all off in her `jepa_ema` arm): continuous time, edge head, dense attention,
      hierarchical hint, input delta, linear skip, residual head, latent norm.
"""

from itertools import permutations

import torch
from torch import Tensor, nn
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import coalesce, remove_self_loops

from dygssl.dynamic_graph import DynamicGraph


class DelosPredictor(nn.Module):
    """Predicts the latents of masked node histories and of the next `num_preds` snapshots.

    Args:
        latent_dim: Size D of the encoder latents.
        history_size: Number H of observed snapshots per window.
        num_preds: Number P of future snapshots predicted per window.
        depth: Number of transformer layers.
        heads: Number of attention heads; must divide latent_dim.
        mlp_dim: Hidden width of each layer's MLP.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        latent_dim: int,
        history_size: int,
        num_preds: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        dropout: float,
    ) -> None:
        """Create the learned tokens, the time embedding and the transformer layers."""
        super().__init__()
        self.history_size = history_size
        self.num_preds = num_preds
        self.mask_token = nn.Parameter(torch.zeros(latent_dim))
        self.new_node_token = nn.Parameter(torch.zeros(latent_dim))
        self.time_embedding = nn.Parameter(torch.zeros(history_size + num_preds, 1, latent_dim))
        for parameter in (self.mask_token, self.new_node_token, self.time_embedding):
            nn.init.trunc_normal_(parameter, std=0.02)
        self.identity_projection = nn.Linear(latent_dim, latent_dim)
        self.layers = nn.ModuleList(
            SpacetimeTransformerLayer(latent_dim, heads, mlp_dim, dropout) for _ in range(depth)
        )
        self.final_norm = nn.LayerNorm(latent_dim)
        self.output_projection = nn.Linear(latent_dim, latent_dim)

    def forward(
        self, history_latents: Tensor, history_windows: list[DynamicGraph], masked_nodes: Tensor
    ) -> Tensor:
        """Predict the latents of every token of each window.

        Args:
            history_latents: Float tensor of shape [num_windows, H, num_nodes, D].
            history_windows: One DynamicGraph of H snapshots per window (structure and activity).
            masked_nodes: Long tensor of shape [num_masked]; their history at t >= 1 is hidden.

        Returns:
            Float tensor of shape [num_windows, H + P, num_nodes, D]. Rows t >= H are the
            forecasts; rows 1..H-1 of masked nodes are the masked-history reconstructions.
        """
        num_windows, num_steps = history_latents.shape[0], self.history_size + self.num_preds
        num_nodes, latent_dim = history_latents.shape[2], history_latents.shape[3]
        active = window_activity(history_windows, self.num_preds)
        tokens = self.build_input_tokens(history_latents, active, masked_nodes)
        edge_index = build_spacetime_edge_index(history_windows, active, self.num_preds)
        hidden = tokens.reshape(-1, latent_dim)
        for layer in self.layers:
            hidden = layer(hidden, edge_index)
        predictions = self.output_projection(self.final_norm(hidden))
        return predictions.view(num_windows, num_steps, num_nodes, latent_dim)

    def build_input_tokens(
        self, history_latents: Tensor, active: Tensor, masked_nodes: Tensor
    ) -> Tensor:
        """Build the input tokens: visible latents, or mask queries anchored on each node.

        Every token starts as mask token + time embedding + a projection of the node's latent
        at t = 0 (or a learned token if the node is absent at t = 0). Visible history tokens
        (active, and not masked for t >= 1) are replaced by latent + time embedding.

        Args:
            history_latents: Float tensor of shape [num_windows, H, num_nodes, D].
            active: Bool tensor of shape [num_windows, H + P, num_nodes].
            masked_nodes: Long tensor of shape [num_masked].

        Returns:
            Float tensor of shape [num_windows, H + P, num_nodes, D].
        """
        first_step_active = active[:, 0].unsqueeze(-1)
        anchor = torch.where(first_step_active, history_latents[:, 0], self.new_node_token)
        queries = (
            self.mask_token + self.time_embedding + self.identity_projection(anchor).unsqueeze(1)
        )
        is_visible = active[:, : self.history_size].clone()
        is_visible[:, 1:, masked_nodes] = False
        history_tokens = torch.where(
            is_visible.unsqueeze(-1),
            history_latents + self.time_embedding[: self.history_size],
            queries[:, : self.history_size],
        )
        return torch.cat([history_tokens, queries[:, self.history_size :]], dim=1)


class SpacetimeTransformerLayer(nn.Module):
    """Pre-norm transformer layer whose attention follows the spacetime token graph.

    Args:
        latent_dim: Token size D.
        heads: Number of attention heads.
        mlp_dim: Hidden width of the MLP.
        dropout: Dropout rate.
    """

    def __init__(self, latent_dim: int, heads: int, mlp_dim: int, dropout: float) -> None:
        """Create the attention and MLP blocks."""
        super().__init__()
        self.attention_norm = nn.LayerNorm(latent_dim)
        self.attention = TransformerConv(
            latent_dim, latent_dim // heads, heads=heads, dropout=dropout, root_weight=False
        )
        self.attention_output = nn.Sequential(
            nn.Linear(latent_dim, latent_dim), nn.Dropout(dropout)
        )
        self.mlp_norm = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, latent_dim),
            nn.Dropout(dropout),
        )

    def forward(self, tokens: Tensor, edge_index: Tensor) -> Tensor:
        """Apply attention then MLP, each with a residual connection.

        Args:
            tokens: Float tensor of shape [num_tokens, D].
            edge_index: Long tensor of shape [2, num_allowed_pairs] (key -> query).

        Returns:
            Float tensor of shape [num_tokens, D].
        """
        attended = self.attention(self.attention_norm(tokens), edge_index)
        tokens = tokens + self.attention_output(attended)
        return tokens + self.mlp(self.mlp_norm(tokens))


def window_activity(history_windows: list[DynamicGraph], num_preds: int) -> Tensor:
    """Stack each window's activity and carry the last history step over the future steps.

    Args:
        history_windows: One DynamicGraph of H snapshots per window.
        num_preds: Number P of future steps.

    Returns:
        Bool tensor of shape [num_windows, H + P, num_nodes].
    """
    history_active = torch.stack(
        [
            torch.stack([snapshot.active_node_mask for snapshot in window.snapshots])
            for window in history_windows
        ]
    )
    future_active = history_active[:, -1:].expand(-1, num_preds, -1)
    return torch.cat([history_active, future_active], dim=1)


def build_spacetime_edge_index(
    history_windows: list[DynamicGraph], active: Tensor, num_preds: int
) -> Tensor:
    """Build the allowed (key, query) token pairs of a batch of windows.

    Token (window b, step t, node i) has index (b * num_steps + t) * num_nodes + i. Pairs are
    same-step graph edges (future steps reuse the last history step's edges) and the same node
    at two different steps, kept only when both tokens are active; every token also attends to
    itself, so no softmax row is empty.

    Args:
        history_windows: One DynamicGraph of H snapshots per window.
        active: Bool tensor of shape [num_windows, H + P, num_nodes].
        num_preds: Number P of future steps.

    Returns:
        Long tensor of shape [2, num_allowed_pairs], de-duplicated.
    """
    num_windows, num_steps, num_nodes = active.shape
    token_ids = torch.arange(active.numel(), device=active.device).view(active.shape)
    pairs = []
    for window_idx, window in enumerate(history_windows):
        step_edges = [snapshot.edge_index for snapshot in window.snapshots]
        step_edges += [window.snapshots[-1].edge_index] * num_preds
        for step_idx, edge_index in enumerate(step_edges):
            pairs.append(edge_index + (window_idx * num_steps + step_idx) * num_nodes)
    for first_step, second_step in permutations(range(num_steps), 2):
        pairs.append(
            torch.stack(
                [token_ids[:, first_step].reshape(-1), token_ids[:, second_step].reshape(-1)]
            )
        )
    edge_index = torch.cat(pairs, dim=1)
    active_tokens = active.reshape(-1)
    edge_index = edge_index[:, active_tokens[edge_index[0]] & active_tokens[edge_index[1]]]
    edge_index, _ = remove_self_loops(edge_index)
    self_loops = token_ids.reshape(1, -1).repeat(2, 1)
    return coalesce(torch.cat([edge_index, self_loops], dim=1), num_nodes=active.numel())
