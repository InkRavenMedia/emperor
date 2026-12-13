"""Concrete standalone expert selection through the package boundary."""

import pytest
import torch

from emperor.experts import (
    DenseMixtureOfExpertsConfig,
    SoftMixtureOfExpertsConfig,
    SparseTopKMixtureOfExpertsConfig,
)
from models.catalog import model_package


@pytest.mark.parametrize("variant", ("linear", "linear_adaptive"))
@pytest.mark.parametrize(
    "choice",
    (
        DenseMixtureOfExpertsConfig,
        SparseTopKMixtureOfExpertsConfig,
        SoftMixtureOfExpertsConfig,
    ),
)
def test_standalone_expert_selection_and_gradients(variant, choice):
    package = model_package(f"experts/{variant}")
    config = package.build_configuration(
        config_overrides={
            "expert_option": choice,
            "num_experts": 4,
            # Only sparse routing should read this setting.
            "top_k": 2 if choice is SparseTopKMixtureOfExpertsConfig else 9,
            "slots_per_expert": 3,
            "hidden_dim": 8,
            "batch_size": 2,
        }
    )
    stack = config.experiment_config.model_config.stack_config
    mixture = stack.layer_config.layer_model_config
    assert type(mixture) is choice
    if choice is SoftMixtureOfExpertsConfig:
        assert mixture.slots_per_expert == 3
    else:
        expected_width = 4 if choice is DenseMixtureOfExpertsConfig else 2
        assert mixture.routing_width == mixture.sampler_config.top_k == expected_width

    model = package.build_model(config).eval()
    examples = torch.randn(2, config.input_dim, requires_grad=True)
    outputs = model(examples)
    logits = outputs[0] if isinstance(outputs, tuple) else outputs
    assert logits.shape == (2, config.output_dim)
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    assert examples.grad is not None
    assert torch.isfinite(examples.grad).all()
    if choice is SoftMixtureOfExpertsConfig:
        changed = examples.detach().clone()
        changed[1] += 10
        outputs = model(changed)
        changed_logits = outputs[0] if isinstance(outputs, tuple) else outputs
        torch.testing.assert_close(changed_logits[0], logits[0])
