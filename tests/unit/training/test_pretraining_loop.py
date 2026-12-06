"""Smoke test of the pretraining loop with DELOS on the tiny graph."""

import pandas as pd
import torch

from dygssl.backbones.delos import DelosBackbone
from dygssl.ssl_objectives.delos import DelosObjective
from dygssl.training.pretraining_loop import pretrain_backbone


def test_pretraining_writes_curve_and_best_checkpoint(
    tiny_dynamic_graph, seeded_generator, tmp_path
):
    """Two epochs write two curve rows and a checkpoint equal to the returned weights."""
    (tmp_path / "checkpoints").mkdir()
    backbone = DelosBackbone(num_features=tiny_dynamic_graph.num_features, depth=1, mlp_dim=16)
    pretrain_backbone(
        backbone,
        DelosObjective(embedding_dim=backbone.embedding_dim, windows_per_step=2),
        training_graph=tiny_dynamic_graph,
        validation_graph=tiny_dynamic_graph,
        diagnostics={},
        num_epochs=2,
        steps_per_epoch=2,
        learning_rate=1e-3,
        early_stopping_patience=5,
        diagnostics_every_n_epochs=1,
        run_folder=tmp_path,
        generator=seeded_generator,
    )
    training_curve = pd.read_csv(tmp_path / "training_curve.csv")
    assert training_curve["epoch"].tolist() == [1, 2]
    assert {"train_loss", "train_loss_future", "val_loss"} <= set(training_curve.columns)
    saved_weights = torch.load(tmp_path / "checkpoints" / "backbone.pt")
    for name, value in backbone.state_dict().items():
        assert torch.equal(saved_weights[name], value)
