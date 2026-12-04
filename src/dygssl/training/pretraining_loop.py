"""SSL pretraining loop: optimise a backbone with an SSL objective on training-period snapshots."""

from pathlib import Path

import torch

from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.diagnostics.protocol import RepresentationDiagnostic
from dygssl.dynamic_graph import DynamicGraph
from dygssl.ssl_objectives.protocol import SSLObjective


def pretrain_backbone(
    backbone: DynamicGraphBackbone,
    ssl_objective: SSLObjective,
    training_graph: DynamicGraph,
    diagnostics: dict[str, RepresentationDiagnostic],
    num_epochs: int,
    learning_rate: float,
    diagnostics_every_n_epochs: int,
    run_folder: Path,
    generator: torch.Generator,
) -> None:
    """Pretrain `backbone` with `ssl_objective`, logging losses and diagnostics.

    Args:
        backbone: Encoder to pretrain; updated in place.
        ssl_objective: SSL objective; its own parameters (heads, predictors) are trained too.
        training_graph: Graph restricted to the training-period snapshots (invariant A.5.2).
        diagnostics: Representation diagnostics by registry name.
        num_epochs: Number of optimisation epochs.
        learning_rate: Optimiser learning rate.
        diagnostics_every_n_epochs: Compute the diagnostics every this many epochs.
        run_folder: Run folder; receives training_curve.csv and checkpoints/.
        generator: Source of all randomness.

    Raises:
        NotImplementedError: Always, until the loop is implemented (task board INF-03).
    """
    raise NotImplementedError(
        "Per epoch: compute_loss, backward, optimizer step, after_optimizer_step; every "
        "diagnostics_every_n_epochs epochs run the diagnostics; append losses and diagnostics "
        "to training_curve.csv; save the final backbone weights to run_folder/checkpoints/."
    )
