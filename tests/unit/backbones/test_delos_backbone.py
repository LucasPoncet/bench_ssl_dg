"""Unit tests for the DELOS backbone and its predictor on the tiny graph."""

import torch

from dygssl.backbones.delos import history_snapshot_indices, slice_windows

HISTORY_SIZE = 3


def test_masked_history_latents_are_never_read(tiny_dynamic_graph, small_delos_backbone):
    """Changing a masked node's latents at t >= 1 leaves every prediction unchanged."""
    history_indices = history_snapshot_indices(torch.tensor([2]), HISTORY_SIZE)
    windows = slice_windows(tiny_dynamic_graph, history_indices)
    latents = small_delos_backbone.encoder(tiny_dynamic_graph)[history_indices]
    masked_nodes = torch.tensor([1])
    changed_latents = latents.clone()
    changed_latents[:, 1:, 1] += 5.0
    with torch.no_grad():
        predictions = small_delos_backbone.predictor(latents, windows, masked_nodes)
        changed_predictions = small_delos_backbone.predictor(changed_latents, windows, masked_nodes)
    assert predictions.shape == (1, HISTORY_SIZE + 1, tiny_dynamic_graph.num_nodes, 128)
    assert torch.allclose(predictions, changed_predictions)


def test_encoder_output_mode_returns_inner_encoder_latents(
    tiny_dynamic_graph, small_delos_backbone
):
    """output="encoder" returns exactly the inner encoder's latents."""
    small_delos_backbone.output = "encoder"
    with torch.no_grad():
        assert torch.equal(
            small_delos_backbone(tiny_dynamic_graph),
            small_delos_backbone.encoder(tiny_dynamic_graph),
        )
