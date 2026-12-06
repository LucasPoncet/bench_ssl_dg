"""STDGL objective: disentangle temporal shift from temporal consistency embeddings.

STDGL (Liu, Wen, Cao, Yang, Li, Zaiane, WSDM 2024, https://doi.org/10.1145/3616855.3635765),
pre-training stage (sections 3.2.3 and 3.2.4); no reference code is public, this port follows
the paper. With F_s, F_c the backbone's shift and consistency embeddings, the cross decoder
gives H^{a,b} = MLP(F_s^a + F_c^b) and the reconstructed adjacency A_hat^{a,b} = H^{a,b} H^{a,b}^T.
For consecutive snapshots t - 1, t of the training graph:

    L_t   = sum_t [dis(F_c^t, F_c^{t-1}) - dis(F_s^t, F_s^{t-1}) + beta]_+               (Eq. 2)
    L_rec = sum_t dis(A_hat^{t,t}, A^t)
            + sum_t [dis(A_hat^{t,t-1}, A^t) + dis(A_hat^{t-1,t}, A^{t-1})]              (Eq. 3)
    L_d   = sum_t MMD^2(rows of A_hat^{t,t}, rows of A_hat^{t,t-1}), Gaussian kernel     (Eq. 4)
    L     = L_t + lambda_rec L_rec + lambda_d L_d,  lambda_rec = 0.01, lambda_d = 0.05

Deviations from the paper:
    - Eq. 2 has no hinge. Written that way, beta has no effect and the loss is unbounded below
      (the shift distance can grow without limit), so we take max(0, .) of each term, which
      makes beta the margin the paper calls a "toleration value". Beta is not given in the
      paper (`tolerance`, default 1.0).
    - `dis` is a mean, not a sum: over the nodes active at t - 1 and t of the squared distance
      (L_t), and over the adjacency entries between active nodes (L_rec). The sums over time
      are kept.
    - L_rec is computed exactly without building A_hat:
      ||H H^T - A||_F^2 = ||H^T H||_F^2 - 2 sum_{(i, j) in E} a_ij h_i . h_j + ||A||_F^2.
    - L_d compares the rows over all active columns, exactly, through D x D Gram matrices, but
      only `num_discrepancy_nodes` rows per snapshot pair (nodes active at t - 1 and t, drawn
      with the generator) enter the estimator; the paper uses all N_t rows, which is O(N_t^3).
      The kernel bandwidth is not given: k(x, y) = exp(-||x - y||^2 / b), with b the mean
      pairwise squared distance of the sample (no gradient through b).
    - L_t and L_d only use nodes active at both t - 1 and t (section 4.5.3 implies this);
      L_rec only uses the nodes active in the reconstructed snapshot.
    - The cross decoder's MLP is not specified: Linear-ReLU-Linear of width embedding_dim.
    - Two consecutive snapshots, the paper's best setting (Table 7); not configurable.
    - Not ported: the pre-training loss kept as an auxiliary loss (lambda_pt = 0.5) while
      fine-tuning on a downstream task, because the evaluation protocols are shared by every
      method of the benchmark.
"""

import torch
from torch import Tensor, nn
from torch.nn import functional
from torch_geometric.utils import coalesce

from dygssl.backbones.stdgl import StdglBackbone
from dygssl.dynamic_graph import DynamicGraph, GraphSnapshot
from dygssl.registry import SSL_OBJECTIVE_REGISTRY
from dygssl.ssl_objectives.protocol import SSLLossOutput, SSLMethodTaxonomy

BANDWIDTH_FLOOR = 1e-12


@SSL_OBJECTIVE_REGISTRY.register("stdgl")
class StdglObjective(nn.Module):
    """Temporal disentangling + topology reconstruction + discrepancy losses (cross decoder).

    Args:
        embedding_dim: Size of the backbone's shift and consistency embeddings.
        tolerance: Margin beta of the temporal disentangling loss.
        reconstruction_weight: Weight lambda_rec of the topology reconstruction loss.
        discrepancy_weight: Weight lambda_d of the discrepancy loss.
        num_discrepancy_nodes: Rows of the reconstructed adjacencies sampled per snapshot pair
            for the discrepancy loss.
    """

    taxonomy = SSLMethodTaxonomy(
        family="contrastive",
        native_graph_type="discrete_time",
        view_or_target_construction=(
            "two consecutive snapshots: consistency embeddings pulled together, shift embeddings"
            " pushed apart, adjacency rebuilt from shift + current or neighbouring consistency"
        ),
        collapse_prevention="margin between shift and consistency distances + reconstruction",
        paper="Liu et al., STDGL, WSDM 2024",
    )
    compatible_backbones = ("stdgl",)

    def __init__(
        self,
        embedding_dim: int,
        tolerance: float = 1.0,
        reconstruction_weight: float = 0.01,
        discrepancy_weight: float = 0.05,
        num_discrepancy_nodes: int = 256,
    ) -> None:
        """Create the cross decoder and store the loss settings."""
        super().__init__()
        self.tolerance = tolerance
        self.reconstruction_weight = reconstruction_weight
        self.discrepancy_weight = discrepancy_weight
        self.num_discrepancy_nodes = num_discrepancy_nodes
        self.cross_decoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def compute_loss(
        self, backbone: StdglBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> SSLLossOutput:
        """Compute L_t + lambda_rec L_rec + lambda_d L_d on every pair of consecutive snapshots.

        Args:
            backbone: The STDGL backbone being trained.
            graph: Training-period graph (or validation snapshots, for model selection).
            generator: Source of the rows drawn for the discrepancy loss.

        Returns:
            The loss and its three terms.
        """
        shift, consistency = backbone.encode_shift_and_consistency(graph)
        is_active = torch.stack([snapshot.active_node_mask for snapshot in graph.snapshots])
        current_hybrids = self.cross_decoder(shift + consistency)
        hybrids_with_previous = self.cross_decoder(shift[1:] + consistency[:-1])
        hybrids_with_next = self.cross_decoder(shift[:-1] + consistency[1:])
        loss_disentangling = temporal_disentangling_loss(
            shift, consistency, is_active, self.tolerance
        )
        loss_reconstruction = topology_reconstruction_loss(
            graph, current_hybrids, hybrids_with_previous, hybrids_with_next
        )
        loss_discrepancy = discrepancy_loss(
            current_hybrids, hybrids_with_previous, is_active, self.num_discrepancy_nodes, generator
        )
        return SSLLossOutput(
            loss=loss_disentangling
            + self.reconstruction_weight * loss_reconstruction
            + self.discrepancy_weight * loss_discrepancy,
            logged_values={
                "loss_temporal_disentangling": loss_disentangling.item(),
                "loss_reconstruction": loss_reconstruction.item(),
                "loss_discrepancy": loss_discrepancy.item(),
            },
        )

    def after_optimizer_step(self, backbone: StdglBackbone) -> None:
        """Do nothing: STDGL has no target encoder."""


def temporal_disentangling_loss(
    shift: Tensor, consistency: Tensor, is_active: Tensor, tolerance: float
) -> Tensor:
    """Eq. 2 with a hinge: sum_t max(0, dis(F_c^t, F_c^{t-1}) - dis(F_s^t, F_s^{t-1}) + beta).

    Pairs of snapshots without a node active at both times contribute 0.

    Args:
        shift: Float tensor of shape [num_snapshots, num_nodes, D].
        consistency: Float tensor of shape [num_snapshots, num_nodes, D].
        is_active: Bool tensor of shape [num_snapshots, num_nodes].
        tolerance: Margin beta.

    Returns:
        Scalar float tensor.
    """
    is_common = is_active[1:] & is_active[:-1]
    num_common = is_common.sum(dim=1)
    consistency_distances = (consistency[1:] - consistency[:-1]).pow(2).sum(dim=-1)
    shift_distances = (shift[1:] - shift[:-1]).pow(2).sum(dim=-1)
    mean_consistency_distances = (consistency_distances * is_common).sum(1) / num_common.clamp(1)
    mean_shift_distances = (shift_distances * is_common).sum(1) / num_common.clamp(1)
    terms = functional.relu(mean_consistency_distances - mean_shift_distances + tolerance)
    return (terms * (num_common > 0)).sum()


def topology_reconstruction_loss(
    graph: DynamicGraph,
    current_hybrids: Tensor,
    hybrids_with_previous: Tensor,
    hybrids_with_next: Tensor,
) -> Tensor:
    """Eq. 3: reconstruct A^t from H^{t,t} and H^{t,t-1}, and A^{t-1} from H^{t-1,t}.

    Args:
        graph: Graph whose adjacencies are reconstructed.
        current_hybrids: H^{t,t} for every t, float tensor of shape [num_snapshots, N, D].
        hybrids_with_previous: H^{t,t-1} for t >= 1, float tensor of shape
            [num_snapshots - 1, N, D].
        hybrids_with_next: H^{t-1,t} for t >= 1, float tensor of shape [num_snapshots - 1, N, D].

    Returns:
        Scalar float tensor.
    """
    snapshots = graph.snapshots
    total = current_hybrids.new_zeros(())
    for snapshot_idx, snapshot in enumerate(snapshots):
        total = total + adjacency_reconstruction_distance(current_hybrids[snapshot_idx], snapshot)
        if snapshot_idx == 0:
            continue
        total = total + adjacency_reconstruction_distance(
            hybrids_with_previous[snapshot_idx - 1], snapshot
        )
        total = total + adjacency_reconstruction_distance(
            hybrids_with_next[snapshot_idx - 1], snapshots[snapshot_idx - 1]
        )
    return total


def adjacency_reconstruction_distance(hybrid_embeddings: Tensor, snapshot: GraphSnapshot) -> Tensor:
    """Mean of (H H^T - A)^2 over the entries between active nodes, without building H H^T.

    Args:
        hybrid_embeddings: Float tensor of shape [num_nodes, D].
        snapshot: Snapshot whose adjacency A (edge (i, j) is A[i, j]) is reconstructed;
            duplicate edges add up.

    Returns:
        Scalar float tensor.
    """
    is_active = snapshot.active_node_mask
    embeddings = hybrid_embeddings * is_active.unsqueeze(1)
    edge_weight = snapshot.edge_weight
    if edge_weight is None:
        edge_weight = embeddings.new_ones(snapshot.edge_index.shape[1])
    is_kept = is_active[snapshot.edge_index[0]] & is_active[snapshot.edge_index[1]]
    edge_index, edge_weight = coalesce(
        snapshot.edge_index[:, is_kept], edge_weight[is_kept], num_nodes=is_active.numel()
    )
    predicted_edge_values = (embeddings[edge_index[0]] * embeddings[edge_index[1]]).sum(dim=1)
    squared_error_sum = (
        (embeddings.T @ embeddings).pow(2).sum()
        - 2 * (edge_weight * predicted_edge_values).sum()
        + edge_weight.pow(2).sum()
    )
    return squared_error_sum.clamp(min=0) / is_active.sum().clamp(min=1) ** 2


def discrepancy_loss(
    current_hybrids: Tensor,
    hybrids_with_previous: Tensor,
    is_active: Tensor,
    num_rows: int,
    generator: torch.Generator,
) -> Tensor:
    """Eq. 4 summed over t >= 1, on `num_rows` rows drawn among nodes active at t - 1 and t.

    Args:
        current_hybrids: H^{t,t}, float tensor of shape [num_snapshots, N, D].
        hybrids_with_previous: H^{t,t-1} for t >= 1, float tensor of shape
            [num_snapshots - 1, N, D].
        is_active: Bool tensor of shape [num_snapshots, N].
        num_rows: Maximum number of rows per snapshot pair.
        generator: Source of the row draws.

    Returns:
        Scalar float tensor.
    """
    total = current_hybrids.new_zeros(())
    for snapshot_idx in range(1, current_hybrids.shape[0]):
        row_nodes = sample_nodes(
            is_active[snapshot_idx] & is_active[snapshot_idx - 1], num_rows, generator
        )
        total = total + row_discrepancy(
            current_hybrids[snapshot_idx],
            hybrids_with_previous[snapshot_idx - 1],
            is_active[snapshot_idx],
            row_nodes,
        )
    return total


def sample_nodes(candidate_mask: Tensor, num_nodes: int, generator: torch.Generator) -> Tensor:
    """Draw up to `num_nodes` distinct nodes among the True entries of `candidate_mask`.

    Args:
        candidate_mask: Bool tensor of shape [N].
        num_nodes: Maximum number of nodes to draw.
        generator: Source of the draw.

    Returns:
        Long tensor of shape [min(num_nodes, num_candidates)], on the mask's device.
    """
    candidates = candidate_mask.nonzero().squeeze(1)
    order = torch.randperm(candidates.numel(), generator=generator)
    return candidates[order[:num_nodes].to(candidates.device)]


def row_discrepancy(
    first_hybrids: Tensor, second_hybrids: Tensor, is_column: Tensor, row_nodes: Tensor
) -> Tensor:
    """Unbiased MMD^2 between rows of A_1 = H_1 H_1^T and A_2 = H_2 H_2^T (Eq. 4).

    Rows are vectors over the columns in `is_column`. Their inner products are read from D x D
    Gram matrices: <A_1[u], A_2[k]> = h_1u^T (H_1^T H_2) h_2k, restricted to those columns.

    Args:
        first_hybrids: H_1, float tensor of shape [N, D].
        second_hybrids: H_2, float tensor of shape [N, D].
        is_column: Bool tensor of shape [N]; the columns (active nodes) of the rows.
        row_nodes: Long tensor of shape [num_rows]; the rows compared in both matrices.

    Returns:
        Scalar float tensor; 0 if there are fewer than 2 rows.
    """
    if row_nodes.numel() < 2:
        return first_hybrids.new_zeros(())
    first_columns, second_columns = first_hybrids[is_column], second_hybrids[is_column]
    first_rows, second_rows = first_hybrids[row_nodes], second_hybrids[row_nodes]
    first_inner = first_rows @ (first_columns.T @ first_columns) @ first_rows.T
    second_inner = second_rows @ (second_columns.T @ second_columns) @ second_rows.T
    cross_inner = first_rows @ (first_columns.T @ second_columns) @ second_rows.T
    first_norms, second_norms = first_inner.diagonal(), second_inner.diagonal()
    first_distances = first_norms[:, None] + first_norms[None, :] - 2 * first_inner
    second_distances = second_norms[:, None] + second_norms[None, :] - 2 * second_inner
    cross_distances = first_norms[:, None] + second_norms[None, :] - 2 * cross_inner
    is_off_diagonal = ~torch.eye(row_nodes.numel(), dtype=torch.bool, device=row_nodes.device)
    first_distances = first_distances[is_off_diagonal].clamp(min=0)
    second_distances = second_distances[is_off_diagonal].clamp(min=0)
    cross_distances = cross_distances.flatten().clamp(min=0)
    bandwidth = (
        torch.cat([first_distances, second_distances, cross_distances])
        .mean()
        .detach()
        .clamp(min=BANDWIDTH_FLOOR)
    )
    return (
        torch.exp(-first_distances / bandwidth).mean()
        - 2 * torch.exp(-cross_distances / bandwidth).mean()
        + torch.exp(-second_distances / bandwidth).mean()
    )
