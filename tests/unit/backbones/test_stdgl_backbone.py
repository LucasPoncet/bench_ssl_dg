"""Unit tests for the STDGL backbone and its two connectivity encoders on the tiny graph."""

from dataclasses import replace

import pytest
import torch

from dygssl.backbones.stdgl import StdglBackbone

CHANGED_SNAPSHOT = 1


def dense_global_connectivity(encoder, edge_index, edge_weight, num_nodes):
    """Eq. 1 and the node aggregation as written: dense sub-graph blocks, F built explicitly."""
    subgraph_size = encoder.subgraph_size
    num_subgraphs = -(-num_nodes // subgraph_size)
    padded_size = num_subgraphs * subgraph_size
    adjacency = torch.zeros(padded_size, padded_size)
    adjacency.index_put_((edge_index[0], edge_index[1]), edge_weight, accumulate=True)
    blocks = torch.stack(
        [
            adjacency[start : start + subgraph_size, start : start + subgraph_size]
            for start in range(0, padded_size, subgraph_size)
        ]
    )
    augmented = blocks * torch.sigmoid(encoder.semantic_augmentation_logits)
    edge_embeddings = torch.einsum("cm,kim->kci", encoder.row_kernels, augmented).unsqueeze(
        3
    ) + torch.einsum("cm,kmj->kcj", encoder.column_kernels, augmented).unsqueeze(2)
    node_embeddings = torch.einsum("dcj,kcij->kid", encoder.aggregation_weights, edge_embeddings)
    node_embeddings = node_embeddings + encoder.aggregation_bias
    return node_embeddings.reshape(padded_size, -1)[:num_nodes]


def test_global_connectivity_matches_dense_edge_convolution(
    tiny_dynamic_graph, small_stdgl_backbone
):
    """The scattered computation equals the explicit [C, M, M] edge convolution, per snapshot."""
    encoder = small_stdgl_backbone.shift_encoder.global_connectivity
    with torch.no_grad():
        encoder.semantic_augmentation_logits.normal_(generator=torch.Generator().manual_seed(1))
    for snapshot in tiny_dynamic_graph.snapshots:
        edge_weight = torch.rand(
            snapshot.edge_index.shape[1], generator=torch.Generator().manual_seed(2)
        )
        with torch.no_grad():
            scattered = encoder.encode_snapshot(
                snapshot.edge_index, edge_weight, tiny_dynamic_graph.num_nodes
            )
            dense = dense_global_connectivity(
                encoder, snapshot.edge_index, edge_weight, tiny_dynamic_graph.num_nodes
            )
        assert torch.allclose(scattered, dense, atol=1e-6)


def test_only_local_connectivity_carries_the_previous_snapshot(
    tiny_dynamic_graph, small_stdgl_backbone
):
    """Changing snapshot 1 changes the local rows >= 1 but only row 1 of the global encoder."""
    snapshots = list(tiny_dynamic_graph.snapshots)
    snapshots[CHANGED_SNAPSHOT] = replace(
        snapshots[CHANGED_SNAPSHOT],
        node_features=snapshots[CHANGED_SNAPSHOT].node_features + 1.0,
        edge_weight=snapshots[CHANGED_SNAPSHOT].edge_weight * 2.0,
    )
    changed_graph = replace(tiny_dynamic_graph, snapshots=snapshots)
    encoder = small_stdgl_backbone.shift_encoder
    with torch.no_grad():
        local_change = encoder.local_connectivity(changed_graph) - encoder.local_connectivity(
            tiny_dynamic_graph
        )
        global_change = encoder.global_connectivity(changed_graph) - encoder.global_connectivity(
            tiny_dynamic_graph
        )
    changed_rows = local_change.abs().sum(dim=(1, 2)) > 0
    assert changed_rows.tolist() == [False, True, True, True]
    assert (global_change.abs().sum(dim=(1, 2)) > 0).tolist() == [False, True, False, False]


def test_outputs_select_shift_consistency_or_their_sum(tiny_dynamic_graph, small_stdgl_backbone):
    """The encoders have separate weights; "both" is the sum of the two embeddings."""
    with torch.no_grad():
        shift, consistency = small_stdgl_backbone.encode_shift_and_consistency(tiny_dynamic_graph)
        outputs = {}
        for output in ("shift", "consistency", "both"):
            small_stdgl_backbone.output = output
            outputs[output] = small_stdgl_backbone(tiny_dynamic_graph)
    assert not torch.allclose(shift, consistency)
    assert torch.equal(outputs["shift"], shift)
    assert torch.equal(outputs["consistency"], consistency)
    assert torch.allclose(outputs["both"], shift + consistency)


def test_unknown_output_is_rejected():
    """An output outside BACKBONE_OUTPUTS raises ValueError."""
    with pytest.raises(ValueError, match="output must be one of"):
        StdglBackbone(num_features=4, output="encoder")
