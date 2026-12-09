"""MaskDGNN objective: reconstruct each snapshot's edges from its activeness-masked version.

MaskDGNN (He, Li, Zhao, Liu, He, Yu, "MaskDGNN: Self-Supervised Dynamic Graph Neural Networks
with Activeness-aware Temporal Masking", IJCAI 2025, https://www.ijcai.org/proceedings/2025/0322);
reference code: https://github.com/sigma-ouc/2025IJCAI-MaskDGNN (`main.py`, `train.py`). Each
snapshot G^t is split into masked edges E_m^t and retained edges E_r^t by
`augmentations/activeness_edge_masking.py`. The backbone encodes the retained graph, an MLP
scores a node pair, y_hat_uv = MLP(concat(h_u, h_v)) (Eq. 15), and the loss is the cross-entropy

    L^t = - sum_{E_m^t} log y_hat - sum_{E_r^t} log y_hat - sum_{E_neg^t} log(1 - y_hat)
                                                                                 (Eq. 9 and 16)

Deviations from the paper:
    - Not ported: the sliding-window gradient aggregation (Eq. 17-19, WinGNN-style
      meta-learning) and the adaptation step taken on every test snapshot. The paper trains
      MaskDGNN end to end on link prediction; the benchmark pretrains every method with the
      shared loop, then evaluates frozen or fine-tuned embeddings with shared protocols.
    - The loss is a mean over all scored pairs of all snapshots, not a sum.
    - The paper does not say how E_neg is drawn or how large it is, and the released training
      script builds labels for one negative per edge without building the pairs. We use the
      sampler the reference code ranks against (`model/utils.py: gen_negative_edges`), with
      one draw per edge: for each edge (u, v), a node w drawn uniformly among all nodes, active
      or not; (u, w) is kept if it is not an edge of the snapshot. Unlike that sampler, we also
      drop w = u and draw from the generator passed in.
    - The MLP is not specified: Linear-ReLU-Linear of width embedding_dim. The reference code
      instead maps each node to one sigmoid scalar and multiplies the two scalars.
    - An undirected edge is scored once, in one direction.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional

from dygssl.augmentations.activeness_edge_masking import (
    ActivenessEdgeMasking,
    undirected_pair_keys,
)
from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph, GraphSnapshot
from dygssl.registry import SSL_OBJECTIVE_REGISTRY
from dygssl.ssl_objectives.protocol import SSLLossOutput, SSLMethodTaxonomy


@SSL_OBJECTIVE_REGISTRY.register("mask_dgnn")
class MaskDgnnObjective(nn.Module):
    """Edge reconstruction from the activeness-masked graph, with sampled negative pairs.

    Args:
        embedding_dim: Size of the backbone's node embeddings.
        mask_ratio: Expected fraction p of the edges masked in each snapshot.
    """

    taxonomy = SSLMethodTaxonomy(
        family="generative",
        native_graph_type="discrete_time",
        view_or_target_construction=(
            "edges between low-activeness nodes are masked in each snapshot; "
            "all edges of the snapshot are reconstructed"
        ),
        collapse_prevention="reconstruction against sampled negative pairs",
        paper="He et al., MaskDGNN, IJCAI 2025",
    )
    compatible_backbones = None

    def __init__(self, embedding_dim: int, mask_ratio: float = 0.2) -> None:
        """Create the edge masking and the edge decoder."""
        super().__init__()
        self.edge_masking = ActivenessEdgeMasking(mask_ratio)
        self.edge_decoder = nn.Sequential(
            nn.Linear(2 * embedding_dim, embedding_dim), nn.ReLU(), nn.Linear(embedding_dim, 1)
        )

    def compute_loss(
        self, backbone: DynamicGraphBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> SSLLossOutput:
        """Mask edges, encode the retained graph and score edges against negative pairs.

        Args:
            backbone: Encoder being pretrained.
            graph: Training-period graph (or validation snapshots, for model selection).
            generator: Source of the mask and negative-pair draws.

        Returns:
            The loss and its mean over the masked, retained and negative pairs.
        """
        retained_graph = self.edge_masking(graph, generator)
        node_embeddings = backbone(retained_graph)
        positive_losses, negative_losses, is_masked = [], [], []
        for snapshot_index, snapshot in enumerate(graph.snapshots):
            edge_pairs = unique_undirected_pairs(snapshot.edge_index, graph.num_nodes)
            negative_pairs = sample_negative_pairs(snapshot, edge_pairs, graph.num_nodes, generator)
            retained_pair_keys = undirected_pair_keys(
                retained_graph.snapshots[snapshot_index].edge_index, graph.num_nodes
            )
            is_masked.append(
                ~torch.isin(undirected_pair_keys(edge_pairs, graph.num_nodes), retained_pair_keys)
            )
            snapshot_embeddings = node_embeddings[snapshot_index]
            positive_losses.append(
                functional.softplus(-self.score_pairs(snapshot_embeddings, edge_pairs))
            )
            negative_losses.append(
                functional.softplus(self.score_pairs(snapshot_embeddings, negative_pairs))
            )
        positive_losses, negative_losses = torch.cat(positive_losses), torch.cat(negative_losses)
        is_masked = torch.cat(is_masked)
        num_pairs = positive_losses.numel() + negative_losses.numel()
        # The embedding term keeps the loss attached to the backbone when no pair is scored.
        loss = (positive_losses.sum() + negative_losses.sum()) / max(
            num_pairs, 1
        ) + 0.0 * node_embeddings.sum()
        return SSLLossOutput(
            loss=loss,
            logged_values={
                "loss_masked_edges": mean_or_zero(positive_losses[is_masked]),
                "loss_retained_edges": mean_or_zero(positive_losses[~is_masked]),
                "loss_negative_pairs": mean_or_zero(negative_losses),
            },
        )

    def score_pairs(self, snapshot_embeddings: Tensor, node_pairs: Tensor) -> Tensor:
        """Return the edge logit of each node pair (Eq. 15, before the sigmoid).

        Args:
            snapshot_embeddings: Float tensor of shape [num_nodes, embedding_dim].
            node_pairs: Long tensor of shape [2, num_pairs].

        Returns:
            Float tensor of shape [num_pairs].
        """
        pair_embeddings = torch.cat(
            [snapshot_embeddings[node_pairs[0]], snapshot_embeddings[node_pairs[1]]], dim=1
        )
        return self.edge_decoder(pair_embeddings).squeeze(1)

    def after_optimizer_step(self, backbone: DynamicGraphBackbone) -> None:
        """Do nothing: the objective has no state to update.

        Args:
            backbone: Encoder being pretrained.
        """


def unique_undirected_pairs(edge_index: Tensor, num_nodes: int) -> Tensor:
    """List every undirected edge once as (smaller node, larger node), without self-loops.

    Args:
        edge_index: Long tensor of shape [2, num_edges].
        num_nodes: Size of the global node set.

    Returns:
        Long tensor of shape [2, num_undirected_edges].
    """
    is_self_loop = edge_index[0] == edge_index[1]
    pair_keys = torch.unique(undirected_pair_keys(edge_index[:, ~is_self_loop], num_nodes))
    return torch.stack([pair_keys // num_nodes, pair_keys % num_nodes])


def sample_negative_pairs(
    snapshot: GraphSnapshot, edge_pairs: Tensor, num_nodes: int, generator: torch.Generator
) -> Tensor:
    """Draw one candidate non-edge (u, w) per edge (u, v), with w uniform among all nodes.

    As in the reference code, w may be inactive in the snapshot. Candidates that are edges of
    the snapshot, or where w = u, are dropped.

    Args:
        snapshot: Snapshot whose edges must be avoided.
        edge_pairs: Long tensor of shape [2, num_undirected_edges], from `unique_undirected_pairs`.
        num_nodes: Size of the global node set.
        generator: Source of the draws.

    Returns:
        Long tensor of shape [2, num_negative_pairs], num_negative_pairs <= num_undirected_edges.
    """
    drawn_nodes = torch.randint(num_nodes, (edge_pairs.shape[1],), generator=generator)
    candidate_pairs = torch.stack([edge_pairs[0], drawn_nodes.to(edge_pairs.device)])
    is_edge = torch.isin(
        undirected_pair_keys(candidate_pairs, num_nodes),
        undirected_pair_keys(snapshot.edge_index, num_nodes),
    )
    is_self_pair = candidate_pairs[0] == candidate_pairs[1]
    return candidate_pairs[:, ~(is_edge | is_self_pair)]


def mean_or_zero(values: Tensor) -> float:
    """Return the mean of `values` as a float, or 0.0 if it is empty."""
    return values.mean().item() if values.numel() > 0 else 0.0
