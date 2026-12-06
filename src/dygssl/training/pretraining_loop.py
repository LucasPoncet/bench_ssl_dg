"""SSL pretraining loop: optimise a backbone with an SSL objective on training-period snapshots."""

import copy
from pathlib import Path

import pandas as pd
import torch

from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.diagnostics.protocol import RepresentationDiagnostic
from dygssl.dynamic_graph import DynamicGraph
from dygssl.ssl_objectives.protocol import SSLObjective

GRADIENT_CLIP_NORM = 1.0
VALIDATION_SEED = 0


def pretrain_backbone(
    backbone: DynamicGraphBackbone,
    ssl_objective: SSLObjective,
    training_graph: DynamicGraph,
    validation_graph: DynamicGraph,
    diagnostics: dict[str, RepresentationDiagnostic],
    num_epochs: int,
    steps_per_epoch: int,
    learning_rate: float,
    early_stopping_patience: int,
    diagnostics_every_n_epochs: int,
    run_folder: Path,
    generator: torch.Generator,
) -> None:
    """Pretrain `backbone` with `ssl_objective`, keeping the weights of the best validation loss.

    Each epoch runs `steps_per_epoch` optimiser steps (AdamW, gradient norm clipped at 1), then
    computes the SSL loss on `validation_graph` with a fixed seed, so that epochs are compared
    on the same draws. Training stops after `early_stopping_patience` epochs without a better
    validation loss. One row per epoch is written to `training_curve.csv` and the best weights
    to `checkpoints/backbone.pt`.

    Args:
        backbone: Encoder to pretrain; updated in place and left with the best weights.
        ssl_objective: SSL objective; its own trainable parameters are optimised too.
        training_graph: Graph restricted to the training-period snapshots (invariant A.5.2).
        validation_graph: Validation-period snapshots, with the preceding context snapshots.
        diagnostics: Representation diagnostics by registry name, run on `training_graph`.
        num_epochs: Maximum number of epochs.
        steps_per_epoch: Optimiser steps per epoch.
        learning_rate: AdamW learning rate.
        early_stopping_patience: Epochs without validation improvement before stopping.
        diagnostics_every_n_epochs: Compute the diagnostics every this many epochs.
        run_folder: Run folder; receives training_curve.csv and checkpoints/backbone.pt.
        generator: Source of all training randomness.
    """
    trainable_parameters = [
        parameter
        for module in (backbone, ssl_objective)
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate)
    best_validation_loss, best_weights, epochs_without_improvement = float("inf"), None, 0
    training_curve = []
    for epoch in range(1, num_epochs + 1):
        epoch_log = {"epoch": epoch}
        epoch_log |= run_training_epoch(
            backbone, ssl_objective, training_graph, optimizer, steps_per_epoch, generator
        )
        epoch_log["val_loss"] = compute_validation_loss(backbone, ssl_objective, validation_graph)
        if epoch % diagnostics_every_n_epochs == 0:
            epoch_log |= run_diagnostics(backbone, training_graph, diagnostics, generator)
        training_curve.append(epoch_log)
        pd.DataFrame(training_curve).to_csv(Path(run_folder) / "training_curve.csv", index=False)
        if epoch_log["val_loss"] < best_validation_loss:
            best_validation_loss, epochs_without_improvement = epoch_log["val_loss"], 0
            best_weights = copy.deepcopy(backbone.state_dict())
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= early_stopping_patience:
            break
    backbone.load_state_dict(best_weights)
    torch.save(best_weights, Path(run_folder) / "checkpoints" / "backbone.pt")


def run_training_epoch(
    backbone: DynamicGraphBackbone,
    ssl_objective: SSLObjective,
    training_graph: DynamicGraph,
    optimizer: torch.optim.Optimizer,
    steps_per_epoch: int,
    generator: torch.Generator,
) -> dict[str, float]:
    """Run `steps_per_epoch` optimiser steps and return the mean loss and logged values."""
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    step_logs = []
    for _ in range(steps_per_epoch):
        optimizer.zero_grad()
        loss_output = ssl_objective.compute_loss(backbone, training_graph, generator)
        loss_output.loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, GRADIENT_CLIP_NORM)
        optimizer.step()
        ssl_objective.after_optimizer_step(backbone)
        step_logs.append({"loss": loss_output.loss.item(), **loss_output.logged_values})
    return {f"train_{name}": value for name, value in pd.DataFrame(step_logs).mean().items()}


@torch.no_grad()
def compute_validation_loss(
    backbone: DynamicGraphBackbone, ssl_objective: SSLObjective, validation_graph: DynamicGraph
) -> float:
    """Return the SSL loss on `validation_graph`, in eval mode and with a fixed seed."""
    backbone.eval()
    validation_generator = torch.Generator().manual_seed(VALIDATION_SEED)
    loss = ssl_objective.compute_loss(backbone, validation_graph, validation_generator).loss
    backbone.train()
    return loss.item()


@torch.no_grad()
def run_diagnostics(
    backbone: DynamicGraphBackbone,
    graph: DynamicGraph,
    diagnostics: dict[str, RepresentationDiagnostic],
    generator: torch.Generator,
) -> dict[str, float]:
    """Return each diagnostic's value on `graph`, computed in eval mode."""
    backbone.eval()
    values = {
        name: diagnostic(backbone, graph, generator) for name, diagnostic in diagnostics.items()
    }
    backbone.train()
    return values
