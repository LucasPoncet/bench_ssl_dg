"""Protocol for SSL objectives (the benchmarked methods) and their taxonomy."""

from dataclasses import dataclass
from typing import Literal, Protocol

import torch
from torch import Tensor

from dygssl.backbones.protocol import DynamicGraphBackbone
from dygssl.dynamic_graph import DynamicGraph


@dataclass(frozen=True)
class SSLMethodTaxonomy:
    """The survey taxonomy; used to generate the methods table.

    Attributes:
        family: SSL family of the method.
        native_graph_type: Graph type the method was designed for.
        view_or_target_construction: One sentence, e.g. "two timespans of the same node".
        collapse_prevention: E.g. "negatives", "EMA target + predictor", "reconstruction".
        paper: E.g. "Xu et al., CLDG, ICDE 2023".
    """

    family: Literal["contrastive", "non_contrastive", "generative", "jepa"]
    native_graph_type: Literal["static", "discrete_time", "continuous_time", "both"]
    view_or_target_construction: str
    collapse_prevention: str
    paper: str


@dataclass(frozen=True)
class SSLLossOutput:
    """Result of one SSL loss computation.

    Attributes:
        loss: Scalar float tensor that requires grad.
        logged_values: Extra scalars to log in training_curve.csv (e.g. loss terms).
    """

    loss: Tensor
    logged_values: dict[str, float]


class SSLObjective(Protocol):
    """Self-supervised objective. Implementations subclass `torch.nn.Module`.

    The objective owns its projection heads, predictors and target encoders. It receives the
    backbone as an argument, so any objective can be paired with any compatible backbone
    (assumption A18).

    Invariants:
        - `compute_loss` returns a finite scalar loss whose gradients reach the backbone's
          parameters.
        - `taxonomy` is filled.
        - All randomness (e.g. augmentations) comes from `generator`.
        - It is only paired with backbones listed in `compatible_backbones` (None = any).

    Attributes:
        taxonomy: Where the method sits in the survey taxonomy.
        compatible_backbones: BACKBONE_REGISTRY names the objective works with, or None if it
            works with any backbone (e.g. a method whose predictor is part of its own backbone).
    """

    taxonomy: SSLMethodTaxonomy
    compatible_backbones: tuple[str, ...] | None

    def compute_loss(
        self, backbone: DynamicGraphBackbone, graph: DynamicGraph, generator: torch.Generator
    ) -> SSLLossOutput:
        """Compute the SSL loss on the (training-period) graph.

        Args:
            backbone: Encoder being pretrained.
            graph: Training-period dynamic graph.
            generator: Source of all randomness.

        Returns:
            The scalar loss and the values to log.
        """
        ...

    def after_optimizer_step(self, backbone: DynamicGraphBackbone) -> None:
        """Update internal state after each optimizer step.

        For example an EMA update of a target encoder; a no-op otherwise.

        Args:
            backbone: Encoder being pretrained.
        """
        ...
