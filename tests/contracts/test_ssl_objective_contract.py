"""Contract test run on every registered SSL objective, paired with each compatible backbone.

Construction rule: the backbone is built with `cls(num_features=graph.num_features)` and the
objective with `cls(embedding_dim=backbone.embedding_dim)`; other parameters have defaults.
"""

import pytest
import torch
from registry_parametrization import registered_names

import dygssl.backbones  # noqa: F401  (importing the packages registers the components)
import dygssl.ssl_objectives  # noqa: F401
from dygssl.registry import BACKBONE_REGISTRY, SSL_OBJECTIVE_REGISTRY
from dygssl.seeding import set_global_seed
from dygssl.ssl_objectives.protocol import SSLLossOutput, SSLMethodTaxonomy


@pytest.mark.parametrize("backbone_name", registered_names(BACKBONE_REGISTRY))
@pytest.mark.parametrize("ssl_objective_name", registered_names(SSL_OBJECTIVE_REGISTRY))
def test_ssl_objective_loss_and_gradients(
    ssl_objective_name: str, backbone_name: str, tiny_dynamic_graph, seeded_generator
):
    """The loss is a finite scalar and its gradients reach the backbone's parameters."""
    compatible_backbones = SSL_OBJECTIVE_REGISTRY.get(ssl_objective_name).compatible_backbones
    if compatible_backbones is not None and backbone_name not in compatible_backbones:
        pytest.skip(f"{ssl_objective_name} is not compatible with backbone {backbone_name}")
    set_global_seed(0)
    backbone = BACKBONE_REGISTRY.get(backbone_name)(num_features=tiny_dynamic_graph.num_features)
    ssl_objective = SSL_OBJECTIVE_REGISTRY.get(ssl_objective_name)(
        embedding_dim=backbone.embedding_dim
    )
    loss_output = ssl_objective.compute_loss(backbone, tiny_dynamic_graph, seeded_generator)
    assert isinstance(loss_output, SSLLossOutput)
    assert loss_output.loss.ndim == 0 and loss_output.loss.requires_grad
    assert torch.isfinite(loss_output.loss)
    loss_output.loss.backward()
    assert any(parameter.grad is not None for parameter in backbone.parameters())
    ssl_objective.after_optimizer_step(backbone)


@pytest.mark.parametrize("ssl_objective_name", registered_names(SSL_OBJECTIVE_REGISTRY))
def test_ssl_objective_taxonomy_is_filled(ssl_objective_name: str):
    """The taxonomy is an SSLMethodTaxonomy with every text field filled."""
    taxonomy = SSL_OBJECTIVE_REGISTRY.get(ssl_objective_name).taxonomy
    assert isinstance(taxonomy, SSLMethodTaxonomy)
    assert taxonomy.view_or_target_construction and taxonomy.collapse_prevention
    assert taxonomy.paper
