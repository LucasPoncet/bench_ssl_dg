"""Unit tests for the CLDG++ objective on the tiny graph."""

import pytest
import torch

from dygssl.backbones.cldg_plus_plus import CldgPlusPlusBackbone
from dygssl.seeding import set_global_seed
from dygssl.ssl_objectives.cldg import build_timespan_view, symmetric_info_nce_loss
from dygssl.ssl_objectives.cldg_plus_plus import (
    CldgPlusPlusObjective,
    build_diffusion_view,
    draw_diffusion_nodes,
    heat_kernel_matrix,
    personalized_pagerank_matrix,
    sample_neighbours,
)

# Path 0 - 1 - 2 with self-loops.
PATH_ADJACENCY = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])


def build_backbone(tiny_dynamic_graph) -> CldgPlusPlusBackbone:
    """A narrow, seeded CLDG++ backbone."""
    set_global_seed(0)
    return CldgPlusPlusBackbone(
        num_features=tiny_dynamic_graph.num_features, hidden_dim=8, embedding_dim=8
    )


@pytest.mark.parametrize("diffusion", ["ppr", "heat"])
def test_same_seed_gives_the_same_loss(diffusion, tiny_dynamic_graph):
    """All randomness comes from the generator: equal seeds give equal losses."""
    backbone = build_backbone(tiny_dynamic_graph)
    objective = CldgPlusPlusObjective(embedding_dim=8, diffusion=diffusion)
    losses = [
        objective.compute_loss(
            backbone, tiny_dynamic_graph, torch.Generator().manual_seed(seed)
        ).loss.item()
        for seed in (1, 1, 2)
    ]
    assert losses[0] == losses[1]
    assert losses[0] != losses[2]


def test_loss_is_the_sum_of_its_three_logged_terms(tiny_dynamic_graph, seeded_generator):
    """The four views share 5 nodes; the logged terms add up to the loss."""
    objective = CldgPlusPlusObjective(embedding_dim=8, num_views=4)
    loss_output = objective.compute_loss(
        build_backbone(tiny_dynamic_graph), tiny_dynamic_graph, seeded_generator
    )
    logged_values = loss_output.logged_values
    assert logged_values["num_contrasted_nodes"] == tiny_dynamic_graph.num_nodes - 1
    assert loss_output.loss.item() == pytest.approx(
        logged_values["loss_local_local"]
        + logged_values["loss_local_global"]
        + logged_values["loss_global_global"],
        rel=1e-5,
    )


def test_both_encoders_receive_gradients(tiny_dynamic_graph, seeded_generator):
    """The loss trains the local and global encoders and the two projection heads."""
    backbone = build_backbone(tiny_dynamic_graph)
    objective = CldgPlusPlusObjective(embedding_dim=8)
    objective.compute_loss(backbone, tiny_dynamic_graph, seeded_generator).loss.backward()
    trained_layers = (
        backbone.local_encoder.second_layer.lin,
        backbone.global_encoder.second_layer.lin,
        objective.local_projection,
        objective.global_projection,
    )
    for layer in trained_layers:
        assert layer.weight.grad.abs().sum() > 0


def test_terms_are_weighted_as_in_the_reference_code():
    """Per pair of views: local-local + (local-global of each view + global-global) / 2."""
    generator = torch.Generator().manual_seed(0)
    local_embeddings = [torch.randn(5, 8, generator=generator) for _ in range(2)]
    global_embeddings = [torch.randn(5, 8, generator=generator) for _ in range(2)]
    objective = CldgPlusPlusObjective(embedding_dim=8, temperature=0.5)
    loss_terms = objective.contrast_views(local_embeddings, global_embeddings)

    def info_nce(first_embeddings, second_embeddings):
        return symmetric_info_nce_loss(first_embeddings, second_embeddings, 0.5).item()

    assert loss_terms["loss_local_local"].item() == pytest.approx(info_nce(*local_embeddings))
    assert loss_terms["loss_global_global"].item() == pytest.approx(
        info_nce(*global_embeddings) / 2
    )
    assert loss_terms["loss_local_global"].item() == pytest.approx(
        (
            info_nce(local_embeddings[0], global_embeddings[0])
            + info_nce(local_embeddings[1], global_embeddings[1])
        )
        / 2
    )


def test_unknown_diffusion_is_refused():
    """The error lists the available diffusions."""
    with pytest.raises(ValueError, match="heat"):
        CldgPlusPlusObjective(embedding_dim=8, diffusion="katz")


def test_personalized_pagerank_solves_its_linear_system():
    """S (I - (1 - alpha) D^-1/2 A D^-1/2) = alpha I, and alpha = 1 gives the identity."""
    degrees = PATH_ADJACENCY.sum(dim=1)
    normalized_adjacency = PATH_ADJACENCY / torch.sqrt(degrees[:, None] * degrees[None])
    diffusion_matrix = personalized_pagerank_matrix(PATH_ADJACENCY, 0.2)
    assert torch.allclose(
        diffusion_matrix @ (torch.eye(3) - 0.8 * normalized_adjacency),
        0.2 * torch.eye(3),
        atol=1e-6,
    )
    assert torch.allclose(personalized_pagerank_matrix(PATH_ADJACENCY, 1.0), torch.eye(3))


def test_personalized_pagerank_reaches_nodes_two_hops_away():
    """Nodes 0 and 2 are not adjacent but get a positive weight, smaller than a direct edge."""
    diffusion_matrix = personalized_pagerank_matrix(PATH_ADJACENCY, 0.2)
    assert 0 < diffusion_matrix[0, 2] < diffusion_matrix[0, 1]


def test_heat_kernel_conserves_mass_and_starts_at_the_identity():
    """Columns of exp(t (A D^-1 - I)) sum to 1; t = 0 gives the identity."""
    diffusion_matrix = heat_kernel_matrix(PATH_ADJACENCY, 10.0)
    assert torch.allclose(diffusion_matrix.sum(dim=0), torch.ones(3), atol=1e-5)
    assert (diffusion_matrix > 0).all()
    assert torch.allclose(heat_kernel_matrix(PATH_ADJACENCY, 0.0), torch.eye(3))


def test_diffusion_nodes_are_the_batch_then_its_hops(tiny_dynamic_graph):
    """In snapshot 0 (path 0-1-2-3-4), node 1 reaches {0, 2} in one hop and {3} in a second."""
    edge_index = tiny_dynamic_graph.snapshots[0].edge_index
    node_batch = torch.tensor([1])
    generator = torch.Generator().manual_seed(0)
    one_hop_nodes, num_target_nodes = draw_diffusion_nodes(edge_index, node_batch, (5,), generator)
    assert one_hop_nodes[0] == 1 and sorted(one_hop_nodes.tolist()) == [0, 1, 2]
    assert num_target_nodes == 1
    two_hop_nodes, num_target_nodes = draw_diffusion_nodes(
        edge_index, node_batch, (5, 5), generator
    )
    assert sorted(two_hop_nodes[:3].tolist()) == [0, 1, 2] and two_hop_nodes[3:].tolist() == [3]
    assert num_target_nodes == 3


def test_fanout_caps_the_neighbours_drawn_per_node(tiny_dynamic_graph):
    """Node 2 has neighbours 1 and 3 in snapshot 0; a fanout of 1 draws each about half the time."""
    edge_index = tiny_dynamic_graph.snapshots[0].edge_index
    generator = torch.Generator().manual_seed(0)
    drawn_neighbours = [
        sample_neighbours(edge_index, torch.tensor([2, 0]), 1, generator) for _ in range(200)
    ]
    assert all(sorted(neighbours.tolist()) in ([1, 1], [1, 3]) for neighbours in drawn_neighbours)
    num_draws_of_node_3 = sum(3 in neighbours.tolist() for neighbours in drawn_neighbours)
    assert 60 < num_draws_of_node_3 < 140
    all_neighbours = sample_neighbours(edge_index, torch.tensor([2, 0]), 5, generator)
    assert sorted(all_neighbours.tolist()) == [1, 1, 3]


def test_diffusion_view_sends_edges_to_the_target_nodes_only(tiny_dynamic_graph):
    """The global view has one weighted edge from every diffusion node to every target node."""
    view = build_timespan_view(tiny_dynamic_graph, 0, 1)
    diffusion_nodes = torch.tensor([1, 0, 2])
    global_view = build_diffusion_view(view, diffusion_nodes, 2, "ppr", 0.2, 10.0)
    global_snapshot, view_snapshot = global_view.snapshots[0], view.snapshots[0]
    assert global_snapshot.edge_index.tolist() == [[1, 1, 0, 0, 2, 2], [1, 0, 1, 0, 1, 0]]
    # Nodes 1, 0, 2 induce the path 0 - 1 - 2: node 1 is the middle node, at position 0.
    path_adjacency = torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]])
    diffusion_matrix = personalized_pagerank_matrix(path_adjacency, 0.2)
    assert torch.allclose(global_snapshot.edge_weight, diffusion_matrix[:, :2].flatten())
    assert torch.equal(global_snapshot.node_features, view_snapshot.node_features)
    assert torch.equal(global_snapshot.active_node_mask, view_snapshot.active_node_mask)
    assert view_snapshot.edge_index.shape[1] == 8
