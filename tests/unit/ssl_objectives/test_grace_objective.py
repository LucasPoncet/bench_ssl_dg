"""GRACE parity with the two directional losses in CRIPAC-DIG/GRACE, model.py."""

from dataclasses import replace

import pytest
import torch
from torch.nn import functional

from dygssl.backbones.grace import GraceBackbone
from dygssl.ssl_objectives.grace import GraceObjective


def _reference_loss(first, second, temperature):
    """Compute Eqs. 1-2 directly, independently of the concatenated-logit implementation."""
    first, second = functional.normalize(first), functional.normalize(second)
    between = torch.exp(first @ second.T / temperature)
    within_first = torch.exp(first @ first.T / temperature)
    within_second = torch.exp(second @ second.T / temperature)
    first_denom = between.sum(1) + within_first.sum(1) - within_first.diag()
    second_denom = between.sum(0) + within_second.sum(1) - within_second.diag()
    return (
        -0.5 * ((between.diag() / first_denom).log() + (between.diag() / second_denom).log()).mean()
    )


@pytest.mark.parametrize("batch_size", [0, 3, 32])
def test_loss_and_gradients_match_reference(tiny_dynamic_graph, seeded_generator, batch_size):
    """Check all encoder and projector gradients, including a short final block."""
    graph = tiny_dynamic_graph.up_to(0)
    snapshot = graph.snapshots[0]
    snapshot = replace(snapshot, node_features=snapshot.node_features.double(), edge_weight=None)
    graph = replace(graph, snapshots=[snapshot])
    backbone = GraceBackbone(graph.num_features, 8, activation="prelu").double()
    objective = GraceObjective(8, projection_hidden_dim=5, batch_size=batch_size).double()
    generator = seeded_generator.clone_state()
    global_state = torch.get_rng_state()
    output = objective.compute_loss(backbone, graph, seeded_generator)
    assert torch.equal(torch.get_rng_state(), global_state)
    assert output.logged_values["num_contrasted_nodes"] == 5

    # Reference train.py draws both edge masks before either column mask.
    edges = snapshot.edge_index
    views = [edges[:, torch.rand(edges.shape[1], generator=generator) >= p] for p in (0.2, 0.4)]
    projections = []
    for view_edges, rate in zip(views, (0.3, 0.4), strict=True):
        features = snapshot.node_features.clone()
        features[:, torch.rand(graph.num_features, generator=generator) < rate] = 0
        view = replace(snapshot, edge_index=view_edges, node_features=features)
        nodes = backbone(replace(graph, snapshots=[view]))[0][snapshot.active_node_mask]
        head = objective.projection_head
        projections.append(head[2](functional.elu(head[0](nodes))))
    expected = _reference_loss(*projections, temperature=0.4)
    torch.testing.assert_close(output.loss, expected, atol=1e-12, rtol=1e-10)
    parameters = [*backbone.parameters(), *objective.parameters()]
    actual_gradients = torch.autograd.grad(output.loss, parameters)
    expected_gradients = torch.autograd.grad(expected, parameters)
    torch.testing.assert_close(actual_gradients, expected_gradients, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("num_active", [0, 1, 5])
def test_identical_embeddings(tiny_dynamic_graph, seeded_generator, num_active):
    """Every anchor has 2N-1 candidates; no active nodes gives a differentiable zero."""
    snapshot = tiny_dynamic_graph.snapshots[0]
    snapshot = replace(
        snapshot,
        active_node_mask=torch.arange(tiny_dynamic_graph.num_nodes) < num_active,
        edge_index=snapshot.edge_index[:, :0],
        edge_weight=None,
        node_features=torch.zeros_like(snapshot.node_features),
    )
    graph = replace(tiny_dynamic_graph, snapshots=[snapshot])
    backbone = GraceBackbone(graph.num_features, 8)
    objective = GraceObjective(8, batch_size=3)
    loss = objective.compute_loss(backbone, graph, seeded_generator).loss
    torch.testing.assert_close(loss, torch.tensor(float(max(1, 2 * num_active - 1))).log())
    loss.backward()
    assert all(parameter.grad is not None for parameter in backbone.parameters())


@pytest.mark.parametrize("params", [{"temperature": 0}, {"batch_size": -1}])
def test_invalid_loss_parameters(params):
    """Reject invalid temperature and block size before training."""
    with pytest.raises(ValueError):
        GraceObjective(8, **params)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grace_cuda_with_cpu_generator(tiny_dynamic_graph, seeded_generator):
    """Run blocked loss and backward on GPU with the training script's CPU generator."""
    graph = tiny_dynamic_graph.up_to(0).to(torch.device("cuda"))
    backbone = GraceBackbone(graph.num_features, 8, activation="prelu").cuda()
    objective = GraceObjective(8, batch_size=3).cuda()
    loss = objective.compute_loss(backbone, graph, seeded_generator).loss
    assert loss.is_cuda and torch.isfinite(loss)
    loss.backward()
    for parameter in [*backbone.parameters(), *objective.parameters()]:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
