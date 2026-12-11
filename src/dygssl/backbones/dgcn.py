"""DGCN backbone: one Dice-weighted GCN layer per snapshot, its weight evolved by a matrix LSTM.

DGCN (Gao, Zhu, Zhang, Wang, Li, "A Novel Representation Learning for Dynamic Graphs Based on
Graph Convolutional Networks", IEEE Transactions on Cybernetics 53(6), 2023,
https://doi.org/10.1109/TCYB.2022.3159661), sections III-B to III-D; reference code:
https://github.com/cgao-comp/DGCN (`code/pygcn/layers.py`, `code/pygcn/models.py`,
`code/pygcn/utils.py`). At time step t, one GCN layer aggregates over the adjacency plus the new
Dice similarity, which counts each node as one of its own neighbours (Eq. 2-3):

    S_new(i, j) = 2 |N[i] ∩ N[j]| / (|N[i]| + |N[j]|),    N[v] = N(v) ∪ {v}
    H^t = ReLU(D^-1/2 S_hat D^-1/2 X^t W^t),                S_hat = A^t + phi S_new^t + I

with D = rowsum(S_hat); S_new(i, i) = 1, so the diagonal of S_hat is 1 + phi. The weight of the
layer is evolved from the previous time step's by a matrix LSTM, W^t = LSTM(W^{t-1}) (Eq. 7), so
the number of parameters does not grow with time; W^t does not depend on the graph. The DGI loss
lives in `ssl_objectives/dgcn.py`; it encodes a graph and its feature-shuffled copy with
`encode_with_same_edges`.

Snapshot k of the graph passed in is encoded with W^{k+1}: the weights depend on the position in
that graph, not on the snapshot's absolute index, so the backbone must be given graphs that start
at the dataset's first snapshot. The DGCN presets make the validation graph start there too
(`training.validation_context_snapshots`). An objective that encodes one-snapshot views (e.g.
`cldg`) would only train W^1 and never the LSTM.

Deviations from the paper:
    - Algorithm 1 initialises W^1 and B only as trainable parameters, and the GCN weights are
      "not trained anymore" once the LSTM generates them; the paper does not say whether the
      LSTM itself is trained. Here W^1 and the LSTM are trained jointly, by backpropagation
      through the unrolled LSTM, on the loss of every training snapshot (as in EvolveGCN-O); the
      validation and test snapshots are encoded by unrolling the LSTM further.
    - Each LSTM gate applies two matrices M and U to W^{t-1}, as written in Eq. 7 and as in the
      reference gate. M and U are f x f, since the paper's d x N and N x N do not match W^t of
      shape f x d; the bias Q is an f x d matrix, as in the reference gate (the paper: a
      vector). The cell state starts at zero, and the gates are initialised as in the
      reference code. At initialisation W^t then shrinks at every step (||W^30|| ~ 1e-6 on MOOC);
      in our MOOC runs, training removed this within about a hundred steps.
    - The adjacency A is binary and symmetric, without self-loops; edge weights are ignored.
    - The node features are the dataset's; the paper uses one-hot node degrees (link
      prediction) or adjacency rows (node clustering).

Deviations from the reference code:
    - The reference code trains one model per snapshot in sequence: W^t starts from the
      evolution cell's output on the trained W^{t-1}, then is trained again on snapshot t, and
      the evolution cell never receives a gradient. We follow the paper, so that one backbone is
      trained on all training snapshots by the shared loop and can then be frozen.
    - The evolution cell is the paper's LSTM (forget, input, output and candidate gates, cell
      state); the reference `mat_LSTM_cell` is EvolveGCN's GRU-style cell (update, reset and
      candidate gates). Each gate is a port of the reference `mat_LSTM_gate`.
    - The Dice term is on (phi = 0.6, the paper's best value); the released `train_dgcn.py` sets
      `dice = 0.0`. S_new follows Eq. 2 on every pair within two hops; the reference
      `getSimilariy_modified` applies the closed-neighbourhood correction only to the pairs it
      takes for edges, and looks them up with loop indices instead of node ids.
    - As in Eq. 3: ReLU, no bias, no dropout, and a symmetric normalisation. The reference code
      uses PReLU, a bias, dropout 0.5 on the input features, and normalises rows.
"""

import math

import torch
from torch import Tensor, nn

from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import BACKBONE_REGISTRY


@BACKBONE_REGISTRY.register("dgcn")
class DgcnBackbone(nn.Module):
    """One Dice-weighted GCN layer per snapshot; its weight is evolved over time by a matrix LSTM.

    Causal: the weight used at snapshot t depends on the parameters only, and H^t on snapshot t
    only.

    Args:
        num_features: Number f of node features.
        embedding_dim: Size d of the node embeddings.
        dice_weight: Weight phi of the new Dice similarity in S_hat (0 turns it off).
    """

    def __init__(
        self, num_features: int, embedding_dim: int = 128, dice_weight: float = 0.6
    ) -> None:
        """Create W^1 and the matrix LSTM."""
        super().__init__()
        self.embedding_dim = embedding_dim
        self.dice_weight = dice_weight
        # Same initialisation as the reference `GraphConvolution.reset_parameters`.
        bound = 1.0 / math.sqrt(embedding_dim)
        self.initial_weight = nn.Parameter(
            torch.empty(num_features, embedding_dim).uniform_(-bound, bound)
        )
        self.weight_evolution = MatrixLstm(num_features, embedding_dim)

    def forward(self, graph: DynamicGraph) -> Tensor:
        """Encode every snapshot with its evolved weight (Eq. 3 and 7).

        Args:
            graph: Input dynamic graph; its snapshot k is encoded with W^{k+1}.

        Returns:
            Float tensor of shape [num_snapshots, num_nodes, embedding_dim].
        """
        return self.encode_with_same_edges([graph])[0]

    def encode_with_same_edges(self, graphs: list[DynamicGraph]) -> list[Tensor]:
        """Encode graphs that differ only by their node features, building each adjacency once.

        The `dgcn` objective uses it for a graph and its feature-shuffled copy: the normalised
        adjacency is about 90% of the cost of a forward pass.

        Args:
            graphs: Dynamic graphs with the snapshots and edges of `graphs[0]`; only their node
                features are read. Snapshot k is encoded with W^{k+1}.

        Returns:
            One float tensor of shape [num_snapshots, num_nodes, embedding_dim] per graph.
        """
        edge_graph = graphs[0]
        gcn_weights = self.weight_evolution(self.initial_weight, len(edge_graph.snapshots))
        node_embeddings = [[] for _ in graphs]
        for snapshot_index, gcn_weight in enumerate(gcn_weights):
            normalized_adjacency = dice_normalized_adjacency(
                edge_graph.snapshots[snapshot_index].edge_index,
                edge_graph.num_nodes,
                self.dice_weight,
            )
            for graph, graph_embeddings in zip(graphs, node_embeddings, strict=True):
                aggregated_features = torch.sparse.mm(
                    normalized_adjacency, graph.snapshots[snapshot_index].node_features
                )
                graph_embeddings.append(torch.relu(aggregated_features @ gcn_weight))
        return [torch.stack(graph_embeddings) for graph_embeddings in node_embeddings]


class MatrixLstm(nn.Module):
    """Matrix LSTM of Eq. 7: W^t = LSTM(W^{t-1}), W^{t-1} being both its input and hidden state.

    Args:
        num_rows: Number f of rows of the evolved weight.
        num_columns: Number d of columns of the evolved weight.
    """

    def __init__(self, num_rows: int, num_columns: int) -> None:
        """Create the forget, input, output and candidate gates."""
        super().__init__()
        self.forget_gate = MatrixGate(num_rows, num_columns, nn.Sigmoid())
        self.input_gate = MatrixGate(num_rows, num_columns, nn.Sigmoid())
        self.output_gate = MatrixGate(num_rows, num_columns, nn.Sigmoid())
        self.candidate_gate = MatrixGate(num_rows, num_columns, nn.Tanh())

    def forward(self, initial_weight: Tensor, num_steps: int) -> list[Tensor]:
        """Unroll the LSTM from W^1.

        Args:
            initial_weight: W^1, float tensor of shape [num_rows, num_columns].
            num_steps: Number of weights to return.

        Returns:
            W^1, ..., W^num_steps, each a float tensor of shape [num_rows, num_columns].
        """
        weights = [initial_weight]
        cell_state = torch.zeros_like(initial_weight)
        for _ in range(num_steps - 1):
            previous_weight = weights[-1]
            cell_state = self.forget_gate(previous_weight) * cell_state + self.input_gate(
                previous_weight
            ) * self.candidate_gate(previous_weight)
            weights.append(self.output_gate(previous_weight) * torch.tanh(cell_state))
        return weights


class MatrixGate(nn.Module):
    """One gate of the matrix LSTM: activation(M W + U W + Q), a port of `mat_LSTM_gate`.

    Args:
        num_rows: Number f of rows of the evolved weight.
        num_columns: Number d of columns of the evolved weight.
        activation: Sigmoid for the forget, input and output gates, Tanh for the candidate.
    """

    def __init__(self, num_rows: int, num_columns: int, activation: nn.Module) -> None:
        """Create M and U (f x f, uniform as in the reference code) and Q (f x d, zeros)."""
        super().__init__()
        bound = 1.0 / math.sqrt(num_rows)
        self.input_matrix = nn.Parameter(torch.empty(num_rows, num_rows).uniform_(-bound, bound))
        self.hidden_matrix = nn.Parameter(torch.empty(num_rows, num_rows).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(num_rows, num_columns))
        self.activation = activation

    def forward(self, previous_weight: Tensor) -> Tensor:
        """Compute the gate from W^{t-1}.

        Args:
            previous_weight: W^{t-1}, float tensor of shape [num_rows, num_columns].

        Returns:
            Float tensor of shape [num_rows, num_columns].
        """
        return self.activation(
            self.input_matrix @ previous_weight + self.hidden_matrix @ previous_weight + self.bias
        )


def dice_normalized_adjacency(edge_index: Tensor, num_nodes: int, dice_weight: float) -> Tensor:
    """Return D^-1/2 S_hat D^-1/2, with S_hat = A + phi S_new + I and D = rowsum(S_hat) (Eq. 3).

    Args:
        edge_index: Long tensor of shape [2, num_edges].
        num_nodes: Size of the global node set.
        dice_weight: Weight phi of the new Dice similarity.

    Returns:
        Sparse float tensor of shape [num_nodes, num_nodes].
    """
    adjacency = binary_symmetric_adjacency(edge_index, num_nodes)
    weighted_adjacency = adjacency + sparse_identity(num_nodes, edge_index.device)
    if dice_weight != 0:
        weighted_adjacency = weighted_adjacency + dice_weight * new_dice_similarity(adjacency)
    weighted_adjacency = weighted_adjacency.coalesce()
    inverse_sqrt_degrees = torch.sparse.sum(weighted_adjacency, dim=1).to_dense().rsqrt()
    rows, columns = weighted_adjacency.indices()
    normalized_values = (
        weighted_adjacency.values() * inverse_sqrt_degrees[rows] * inverse_sqrt_degrees[columns]
    )
    return torch.sparse_coo_tensor(
        weighted_adjacency.indices(), normalized_values, weighted_adjacency.shape
    ).coalesce()


def binary_symmetric_adjacency(edge_index: Tensor, num_nodes: int) -> Tensor:
    """Return the binary adjacency of the undirected graph, without self-loops.

    Args:
        edge_index: Long tensor of shape [2, num_edges]; either direction of an edge is enough.
        num_nodes: Size of the global node set.

    Returns:
        Coalesced sparse float tensor of shape [num_nodes, num_nodes] with values 1.
    """
    edge_index = edge_index[:, edge_index[0] != edge_index[1]]
    both_directions = torch.cat([edge_index, edge_index.flip(0)], dim=1)
    unique_pairs = torch.sparse_coo_tensor(
        both_directions,
        torch.ones(both_directions.shape[1], device=edge_index.device),
        (num_nodes, num_nodes),
    ).coalesce()
    return torch.sparse_coo_tensor(
        unique_pairs.indices(), torch.ones_like(unique_pairs.values()), unique_pairs.shape
    ).coalesce()


def new_dice_similarity(adjacency: Tensor) -> Tensor:
    """Return the new Dice similarity (Eq. 2) of every pair of nodes within two hops.

    Args:
        adjacency: Binary symmetric sparse float tensor of shape [num_nodes, num_nodes], without
            self-loops.

    Returns:
        Coalesced sparse float tensor of shape [num_nodes, num_nodes]; 1 on the diagonal, 0 (not
        stored) for pairs more than two hops apart.
    """
    num_nodes = adjacency.shape[0]
    closed_adjacency = (adjacency + sparse_identity(num_nodes, adjacency.device)).coalesce()
    common_neighbour_counts = torch.sparse.mm(closed_adjacency, closed_adjacency).coalesce()
    neighbourhood_sizes = torch.sparse.sum(closed_adjacency, dim=1).to_dense()
    rows, columns = common_neighbour_counts.indices()
    pair_neighbourhood_sizes = neighbourhood_sizes[rows] + neighbourhood_sizes[columns]
    similarities = 2 * common_neighbour_counts.values() / pair_neighbourhood_sizes
    return torch.sparse_coo_tensor(
        common_neighbour_counts.indices(), similarities, adjacency.shape
    ).coalesce()


def sparse_identity(num_nodes: int, device: torch.device) -> Tensor:
    """Return the identity as a sparse float tensor of shape [num_nodes, num_nodes]."""
    diagonal = torch.arange(num_nodes, device=device).repeat(2, 1)
    return torch.sparse_coo_tensor(diagonal, torch.ones(num_nodes, device=device), (num_nodes,) * 2)
