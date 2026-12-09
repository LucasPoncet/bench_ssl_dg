"""Unit tests for the MaskDGNN backbone's frequency-enhancing layer."""

import torch

from dygssl.backbones.mask_dgnn import FrequencyEnhancingLayer, MaskDgnnBackbone

NUM_SNAPSHOTS, NUM_NODES, EMBEDDING_DIM = 7, 5, 6


def test_frequency_layer_matches_the_explicit_fft_of_each_window():
    """Row t equals the last position of IFFT(W * FFT(window ending at t)), for odd and even L."""
    for window_size in (4, 5):
        torch.manual_seed(0)
        layer = FrequencyEnhancingLayer(EMBEDDING_DIM, window_size)
        node_embeddings = torch.randn(NUM_SNAPSHOTS, NUM_NODES, EMBEDDING_DIM)
        frequency_weights = torch.view_as_complex(layer.frequency_weights).t().unsqueeze(1)
        padded = torch.cat([node_embeddings[:1].expand(window_size - 1, -1, -1), node_embeddings])
        with torch.no_grad():
            filtered_embeddings = layer(node_embeddings)
            for snapshot_index in range(NUM_SNAPSHOTS):
                window = padded[snapshot_index : snapshot_index + window_size]
                spectrum = torch.fft.rfft(window, dim=0) * frequency_weights
                expected = torch.fft.irfft(spectrum, n=window_size, dim=0)[-1]
                assert torch.allclose(filtered_embeddings[snapshot_index], expected, atol=1e-5)


def test_backbone_adds_the_filtered_embeddings_to_the_gcn_output(tiny_dynamic_graph):
    """In eval mode (no dropout), forward = GCN embeddings + frequency-filtered embeddings."""
    torch.manual_seed(0)
    backbone = MaskDgnnBackbone(
        num_features=tiny_dynamic_graph.num_features, embedding_dim=8, window_size=3
    ).eval()
    with torch.no_grad():
        gcn_embeddings = backbone.encode_snapshots(tiny_dynamic_graph)
        expected = gcn_embeddings + backbone.frequency_layer(gcn_embeddings)
        assert torch.allclose(backbone(tiny_dynamic_graph), expected)
