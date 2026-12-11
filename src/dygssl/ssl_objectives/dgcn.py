"""DGCN objective: Deep Graph Infomax on every snapshot, with one discriminator shared over time.

DGCN (Gao, Zhu, Zhang, Wang, Li, "A Novel Representation Learning for Dynamic Graphs Based on
Graph Convolutional Networks", IEEE Transactions on Cybernetics 53(6), 2023,
https://doi.org/10.1109/TCYB.2022.3159661), section III-C; reference code:
https://github.com/cgao-comp/DGCN (`code/pygcn/models.py`, class `DGCN`, and
`code/pygcn/train_dgcn.py`). At each time step t, the node features are shuffled row-wise to
build a negative snapshot with the same edges; the backbone embeds both, the readout summarises
the snapshot as g^t = sigmoid(mean_i h_i^t) (Eq. 4), and a bilinear discriminator
D(h, g) = sigmoid(h^T B g) (Eq. 6) separates the true embeddings from the shuffled ones with the
binary cross-entropy (Eq. 5):

    L^t = - sum_i log D(h_i^t, g^t) - sum_j log(1 - D(h~_j^t, g^t))

Deviations from the paper:
    - Only the nodes active at time t take part: their features are shuffled among themselves,
      and the readout and the loss cover them only. In the benchmark's fixed global node set, the
      inactive nodes have no edges and, on MOOC, zero features.
    - The loss is a mean over the nodes of a snapshot, then over the snapshots, not a sum. The
      reference code also takes the mean (`binary_cross_entropy_with_logits`).

Deviations from the reference code:
    - One discriminator B is shared by all time steps, as in the paper; the reference code
      builds a new one with each per-snapshot model.
    - The loss is optimised by the shared pretraining loop on the training snapshots only
      (AdamW, the benchmark's learning rate, early stopping on the validation loss). The
      reference code trains each snapshot's model for up to 200 epochs with Adam (lr 1e-3),
      stops on the training loss, and trains on every snapshot it then evaluates.
    - The permutation comes from the generator passed in, not from the global RNG.
"""

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional

from dygssl.backbones.dgcn import DgcnBackbone
from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph
from dygssl.registry import SSL_OBJECTIVE_REGISTRY
from dygssl.ssl_objectives.protocol import SSLLossOutput, SSLMethodTaxonomy


@SSL_OBJECTIVE_REGISTRY.register("dgcn")
class DgcnObjective(nn.Module):
    """DGI loss on each snapshot: true vs feature-shuffled node embeddings, scored against g^t.

    Args:
        embedding_dim: Size of the backbone's node embeddings.
    """

    taxonomy = SSLMethodTaxonomy(
        family="contrastive",
        native_graph_type="discrete_time",
        view_or_target_construction=(
            "each snapshot vs the same snapshot with its node features shuffled row-wise"
        ),
        collapse_prevention="negatives from the feature-shuffled snapshot (local-global DGI)",
        paper="Gao et al., DGCN, IEEE TCYB 2023",
    )
    compatible_backbones = ("dgcn",)

    def __init__(self, embedding_dim: int) -> None:
        """Create the bilinear discriminator B (Eq. 6), without bias as in the reference code."""
        super().__init__()
        self.discriminator = nn.Linear(embedding_dim, embedding_dim, bias=False)

    def compute_loss(
        self, backbone: DgcnBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> SSLLossOutput:
        """Embed the graph and its feature-shuffled copy, then score both against each readout.

        Args:
            backbone: The `dgcn` backbone being pretrained.
            graph: Training-period graph (or validation snapshots, for model selection).
            generator: Source of the feature permutations.

        Returns:
            The loss (scalar float tensor) and the discriminator's accuracy.
        """
        node_embeddings, shuffled_embeddings = backbone.encode_with_same_edges(
            [graph, shuffle_active_node_features(graph, generator)]
        )
        snapshot_losses, snapshot_accuracies = [], []
        for snapshot_index, snapshot in enumerate(graph.snapshots):
            is_active = snapshot.active_node_mask
            true_embeddings = node_embeddings[snapshot_index][is_active]
            num_active_nodes = true_embeddings.shape[0]
            if num_active_nodes == 0:
                continue
            logits = self.score_against_readout(
                true_embeddings, shuffled_embeddings[snapshot_index][is_active]
            )
            labels = torch.cat(
                [logits.new_ones(num_active_nodes), logits.new_zeros(num_active_nodes)]
            )
            snapshot_losses.append(functional.binary_cross_entropy_with_logits(logits, labels))
            snapshot_accuracies.append(((logits > 0) == labels.bool()).float().mean())
        if not snapshot_losses:
            # The embedding term keeps the loss attached to the backbone when no node is active.
            return SSLLossOutput(loss=0.0 * node_embeddings.sum(), logged_values={})
        discriminator_accuracy = torch.stack(snapshot_accuracies).mean().item()
        return SSLLossOutput(
            loss=torch.stack(snapshot_losses).mean(),
            logged_values={"discriminator_accuracy": discriminator_accuracy},
        )

    def score_against_readout(self, true_embeddings: Tensor, shuffled_embeddings: Tensor) -> Tensor:
        """Return the discriminator logits h^T B g of the true then the shuffled embeddings.

        Args:
            true_embeddings: Float tensor of shape [num_active_nodes, embedding_dim].
            shuffled_embeddings: Float tensor of shape [num_active_nodes, embedding_dim].

        Returns:
            Float tensor of shape [2 * num_active_nodes]: true nodes first, then shuffled ones.
        """
        readout = torch.sigmoid(true_embeddings.mean(dim=0))
        return torch.cat([true_embeddings, shuffled_embeddings]) @ self.discriminator(readout)

    def after_optimizer_step(self, backbone: DynamicGraphBackbone) -> None:
        """Do nothing: the objective has no state to update.

        Args:
            backbone: Encoder being pretrained.
        """


def shuffle_active_node_features(graph: DynamicGraph, generator: torch.Generator) -> DynamicGraph:
    """Return a copy of `graph` whose node features are permuted among the active nodes.

    The DGI corruption: edges, masks and labels are unchanged, and inactive nodes keep their
    features. One permutation per snapshot.

    Args:
        graph: Input dynamic graph (not modified).
        generator: Source of the permutations.

    Returns:
        The corrupted dynamic graph.
    """
    shuffled_snapshots = []
    for snapshot in graph.snapshots:
        active_nodes = snapshot.active_node_mask.nonzero().squeeze(1)
        permutation = torch.randperm(
            active_nodes.numel(), generator=generator, device=generator.device
        )
        node_features = snapshot.node_features.clone()
        node_features[active_nodes] = snapshot.node_features[
            active_nodes[permutation.to(active_nodes.device)]
        ]
        shuffled_snapshots.append(replace(snapshot, node_features=node_features))
    return replace(graph, snapshots=shuffled_snapshots)
