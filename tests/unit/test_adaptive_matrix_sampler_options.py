"""Compatibility boundary between legacy samplers and dense matrix-bias routing."""

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    AdaptiveParameterGroupingScopeOptions,
    MatrixBiasMixture,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixture,
    MatrixWeightsMixtureConfig,
    MeanGroupingConfig,
)
from emperor.layers import LayerState
from support.adaptive_generation import (
    bias_mixture_config,
    matrix_sampler_config,
    weight_mixture_config,
)
from support.adaptive_grouping import linear_stack_config


@pytest.mark.parametrize(
    "sampler",
    [
        matrix_sampler_config(top_k=1),
        matrix_sampler_config(top_k=3, threshold=0.8),
        matrix_sampler_config(top_k=3, switch_loss_weight=0.2),
        matrix_sampler_config(top_k=3, normalize_probabilities_flag=False),
    ],
)
@pytest.mark.parametrize("construction", ["direct", "owner", "overrides"])
def test_legacy_sampler_config_requires_explicit_reconfiguration(sampler, construction):
    legacy = MatrixBiasMixtureConfig(num_experts=3)
    legacy.top_k = sampler.top_k
    legacy.sampler_config = sampler
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="Legacy MatrixBiasMixture.*dense routing"):
        if construction == "direct":
            legacy.build()
        elif construction == "owner":
            AdaptiveLinearLayerConfig(
                input_dim=2,
                output_dim=3,
                bias_flag=True,
                adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
                    bias_config=legacy, model_config=linear_stack_config(2, 3)
                ),
            ).build()
        else:
            bias_mixture_config().build(legacy)
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("key", "legacy_value"),
    [("top_k", 2), ("sampler_config", None)],
)
def test_legacy_constructor_keywords_are_unsupported(key, legacy_value):
    with pytest.raises(TypeError, match=key):
        MatrixBiasMixtureConfig(**{key: legacy_value})


@pytest.mark.parametrize("strict", [False, True])
def test_legacy_bias_checkpoint_rejected_with_nested_module_path(strict):
    model = torch.nn.Sequential(bias_mixture_config().build())
    legacy = {
        (
            key.replace("0.model.", "0.sampler.router.model.", 1)
            if key.startswith("0.model.")
            else key
        ): value
        for key, value in model.state_dict().items()
    }
    legacy["0.sampler.sampler_model.default_loss"] = torch.zeros(())
    with pytest.raises(
        RuntimeError, match="Legacy MatrixBiasMixture sampler checkpoint at 0"
    ):
        model.load_state_dict(legacy, strict=strict)


@pytest.mark.parametrize("grouped", [False, True])
def test_dense_bank_mixers_preserve_existing_layer_state_loss(grouped):
    config = linear_stack_config(2, 3)
    config.layer_config.layer_model_config = AdaptiveLinearLayerConfig(
        input_dim=2,
        output_dim=3,
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            grouping_config=MeanGroupingConfig(
                scope=AdaptiveParameterGroupingScopeOptions.ROWS, chunk_size=2
            )
            if grouped
            else None,
            weight_config=weight_mixture_config(),
            bias_config=bias_mixture_config(),
        ),
    )
    model = config.build().double()
    initial_loss = torch.tensor(0.75, dtype=torch.float64)
    context = torch.tensor([[1.0, 0.5], [-0.5, 1.5]], dtype=torch.float64)
    result = model(LayerState(hidden=context, loss=initial_loss))
    assert result.loss is initial_loss
    assert model(LayerState(hidden=context)).loss is None
    assert model[0].model.get_auxiliary_loss() is None
    if grouped:
        empty_result = model(LayerState(hidden=context[:0], loss=initial_loss))
        assert empty_result.loss is initial_loss


def test_custom_bank_losses_reach_adaptive_linear_and_layer_state():
    class WeightWithLoss(MatrixWeightsMixture):
        def get_auxiliary_loss(self):
            return self.parameter_bank[:, 0, 0]

    class BiasWithLoss(MatrixBiasMixture):
        def get_auxiliary_loss(self):
            return self.parameter_bank[0, 0]

    class WeightWithLossConfig(MatrixWeightsMixtureConfig):
        def _registry_owner(self):
            return WeightWithLoss

    class BiasWithLossConfig(MatrixBiasMixtureConfig):
        def _registry_owner(self):
            return BiasWithLoss

    config = linear_stack_config(2, 3)
    config.layer_config.layer_model_config = AdaptiveLinearLayerConfig(
        input_dim=2,
        output_dim=3,
        bias_flag=True,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            model_config=linear_stack_config(2, 3),
            weight_config=WeightWithLossConfig(num_experts=3),
            bias_config=BiasWithLossConfig(num_experts=2),
        ),
    )
    model = config.build()
    linear = model[0].model
    weight_bank = linear.adaptive_behaviour.weight_model.parameter_bank
    bias_bank = linear.adaptive_behaviour.bias_model.parameter_bank
    expected = weight_bank[:, 0, 0] + bias_bank[0, 0]
    initial_loss = torch.tensor(0.75)
    context = torch.tensor([[1.0, 0.5], [-0.5, 1.5]])
    result = model(LayerState(hidden=context, loss=initial_loss))

    torch.testing.assert_close(linear.get_auxiliary_loss(), expected)
    torch.testing.assert_close(result.loss, initial_loss + expected.mean())
    result.loss.backward()
    torch.testing.assert_close(weight_bank.grad[:, 0, 0], torch.full((3,), 1 / 3))
    torch.testing.assert_close(bias_bank.grad[0, 0], torch.tensor(1.0))
