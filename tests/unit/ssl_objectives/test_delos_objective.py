"""Unit tests for the DELOS objective (EMA target, seeded draws) on the tiny graph."""

import torch

from dygssl.ssl_objectives.delos import DelosObjective


def test_ema_update_is_exact(tiny_dynamic_graph, small_delos_backbone, seeded_generator):
    """After one update, target = m * old_target + (1 - m) * online."""
    objective = DelosObjective(embedding_dim=128, ema_momentum=0.9)
    objective.compute_loss(small_delos_backbone, tiny_dynamic_graph, seeded_generator)
    old_target = [parameter.clone() for parameter in objective.target_encoder.parameters()]
    with torch.no_grad():
        for parameter in small_delos_backbone.encoder.parameters():
            parameter.add_(1.0)
    objective.after_optimizer_step(small_delos_backbone)
    for target, old, online in zip(
        objective.target_encoder.parameters(),
        old_target,
        small_delos_backbone.encoder.parameters(),
        strict=True,
    ):
        assert torch.allclose(target, 0.9 * old + 0.1 * online)


def test_same_seed_gives_same_loss(tiny_dynamic_graph, small_delos_backbone):
    """Two loss computations with the same generator seed are identical."""
    objective = DelosObjective(embedding_dim=128)
    with torch.no_grad():
        first = objective.compute_loss(
            small_delos_backbone, tiny_dynamic_graph, torch.Generator().manual_seed(3)
        )
        second = objective.compute_loss(
            small_delos_backbone, tiny_dynamic_graph, torch.Generator().manual_seed(3)
        )
    assert torch.equal(first.loss, second.loss)
