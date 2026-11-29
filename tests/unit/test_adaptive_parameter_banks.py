"""Independent selection/reduction oracles for complete parameter banks."""

import pytest
import torch

from support.adaptive_generation import (
    bias_mixture_config,
    matrix_sampler_config,
    weight_mixture_config,
)


def test_independent_banks_add_dense_weight_and_bias_updates_to_base():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
    )

    model = (
        AdaptiveLinearLayerConfig(
            input_dim=2,
            output_dim=3,
            bias_flag=True,
            adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
                weight_config=weight_mixture_config(),
                bias_config=bias_mixture_config(),
            ),
        )
        .build()
        .double()
    )
    weight = model.adaptive_behaviour.weight_model
    bias = model.adaptive_behaviour.bias_model
    with torch.no_grad():
        for scorer, distribution in (
            (weight.model, [0.25, 0.05, 0.7]),
            (bias.model, [0.6, 0.3, 0.1]),
        ):
            router = scorer[0].model
            router.weight_params.zero_()
            router.bias_params.copy_(torch.tensor(distribution).log())
    x = torch.tensor([[2.0, 1.0], [-1.0, 3.0]], dtype=torch.float64)
    expected_weight = (
        0.25 * weight.parameter_bank[0]
        + 0.05 * weight.parameter_bank[1]
        + 0.7 * weight.parameter_bank[2]
    )
    expected_bias = (
        0.6 * bias.parameter_bank[0]
        + 0.3 * bias.parameter_bank[1]
        + 0.1 * bias.parameter_bank[2]
    )
    torch.testing.assert_close(
        model(x),
        x @ (model.weight_params + expected_weight) + model.bias_params + expected_bias,
    )
    assert model.weight_params is not None and model.bias_params is not None
    assert "weight_params" in model.state_dict() and "bias_params" in model.state_dict()
    assert model.get_auxiliary_loss() is None


@pytest.mark.parametrize("expert_count", [1, 3])
def test_dense_bias_matches_softmax_bank_math_and_gradients(expert_count):
    model = bias_mixture_config(num_experts=expert_count).build().double()
    scorer = model.model[0].model
    with torch.no_grad():
        scorer.weight_params.copy_(
            torch.tensor([[1.0, -0.4, 0.5], [0.2, 0.3, 0.8]])[:, :expert_count]
        )
        scorer.bias_params.zero_()
        model.parameter_bank.copy_(
            torch.arange(1, expert_count * 3 + 1).reshape(expert_count, 3) / 10
        )
    inputs = torch.tensor(
        [[0.1, 1.7], [-2.0, 0.6]], dtype=torch.float64, requires_grad=True
    )
    base = torch.tensor([[1.0, 0.0, 2.0], [0.0, 2.0, 1.0]], dtype=torch.float64)
    logits = inputs @ scorer.weight_params + scorer.bias_params
    expected = base + logits.softmax(-1) @ model.parameter_bank
    actual = model(base, inputs)
    torch.testing.assert_close(actual, expected)
    targets = (inputs, model.parameter_bank, scorer.weight_params, scorer.bias_params)
    actual_gradients = torch.autograd.grad(actual.square().sum(), targets)
    expected_gradients = torch.autograd.grad(expected.square().sum(), targets)
    for actual_grad, expected_grad in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_grad, expected_grad)
    assert (actual_gradients[1].abs().sum(-1) > 0).all()
    if expert_count > 1:
        assert (actual_gradients[3].abs() > 0).all()
    assert not hasattr(model, "get_auxiliary_loss")


@pytest.mark.parametrize(
    "bank_dtype, scorer_dtype, autocast_enabled",
    [
        (torch.float32, torch.float64, False),
        (torch.float64, torch.float32, False),
        (torch.bfloat16, torch.float32, True),
        (torch.float32, torch.float32, True),
    ],
)
def test_dense_bias_matches_weight_pooling_precision(
    bank_dtype, scorer_dtype, autocast_enabled
):
    bias = bias_mixture_config().build().to(bank_dtype)
    weight = weight_mixture_config().build().to(bank_dtype)
    bias.model.to(scorer_dtype)
    weight.model.to(scorer_dtype)
    weight.model.load_state_dict(bias.model.state_dict())
    with torch.no_grad():
        weight.parameter_bank.copy_(
            bias.parameter_bank[:, None, :].expand_as(weight.parameter_bank)
        )
    inputs = torch.linspace(-1, 1, 16, dtype=scorer_dtype).reshape(-1, 2)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_enabled):
        actual = bias(torch.zeros_like(bias.parameter_bank[0]), inputs)
        expected = weight(torch.zeros_like(weight.parameter_bank[0]), inputs)[:, 0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("expert_count", [1, 4])
def test_dense_weight_router_trains_from_task_loss_for_every_token(expert_count):
    mixture = (
        weight_mixture_config(input_dim=4, output_dim=5, num_experts=expert_count)
        .build()
        .double()
    )
    sequences = torch.eye(4, dtype=torch.float64)[[[0, 1, 2], [3, 1, 0]], :]
    tokens = sequences.flatten(0, 1).requires_grad_()
    with torch.no_grad():
        scorer = mixture.model[0].model
        scorer.weight_params.copy_(torch.eye(4, expert_count, dtype=torch.float64))
        scorer.bias_params.zero_()
        mixture.parameter_bank.copy_(
            torch.arange(expert_count * 20).reshape(expert_count, 4, 5) / 20
        )
    base = torch.zeros(4, 5, dtype=torch.float64)
    scores = tokens @ scorer.weight_params + scorer.bias_params
    shares = scores.softmax(-1)
    expected = torch.einsum(
        "bte,eio->btio", shares.reshape(2, 3, expert_count), mixture.parameter_bank
    )
    actual = mixture(base, tokens).reshape(2, 3, 4, 5)
    torch.testing.assert_close(actual, expected)
    if expert_count > 1:
        assert not torch.allclose(actual[0, 0], actual[0, 1])
    assert not hasattr(mixture, "get_auxiliary_loss")
    task_loss = torch.einsum("bti,btio->bto", sequences, actual).square().mean()
    task_loss.backward()
    assert (mixture.parameter_bank.grad.flatten(1).abs().sum(1) > 0).all()
    if expert_count > 1:
        assert scorer.weight_params.grad.abs().sum() > 0


def test_dense_weight_mixture_rejects_top_k_router_checkpoint():
    mixture = weight_mixture_config().build()
    top_k_checkpoint = {
        ("sampler.router." + key if key.startswith("model.") else key): value
        for key, value in mixture.state_dict().items()
    }
    with pytest.raises(
        RuntimeError, match=r"Unexpected key\(s\).*sampler\.router\.model\."
    ):
        mixture.load_state_dict(top_k_checkpoint)


@pytest.mark.parametrize(
    "bank_dtype,router_dtype",
    [(torch.float32, torch.float64), (torch.float64, torch.float32)],
)
def test_full_weight_bank_preserves_mixed_precision_per_token(bank_dtype, router_dtype):
    model = weight_mixture_config(input_dim=4, output_dim=5, num_experts=4)
    mixture = model.build().to(bank_dtype)
    mixture.model.to(router_dtype)
    tokens = torch.linspace(-1, 1, 64, dtype=router_dtype).reshape(16, 4)
    probabilities = mixture.model.forward_hidden(tokens).softmax(-1)
    base = torch.zeros_like(mixture.parameter_bank[0])
    actual = mixture(base, tokens)
    expected = (probabilities[:, :, None, None] * mixture.parameter_bank).sum(dim=1)
    torch.testing.assert_close(actual, expected, rtol=2e-7, atol=1e-7)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_experts": True},
        {"num_experts": 0},
        {"top_k": 0},
        {"top_k": 4},
    ],
)
def test_invalid_weight_mixture_configuration_fails_early(kwargs):
    with pytest.raises((TypeError, ValueError)):
        weight_mixture_config(**kwargs).build()


@pytest.mark.parametrize("bias", [False, True])
def test_linear_owns_bias_policy_and_constructs_base_parameters(bias, monkeypatch):
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.linears import LinearAbstract

    calls = []
    original = LinearAbstract._create_weight_parameters

    def observe(model):
        calls.append(model)
        return original(model)

    monkeypatch.setattr(LinearAbstract, "_create_weight_parameters", observe)
    layer = AdaptiveLinearLayerConfig(
        input_dim=2,
        output_dim=3,
        bias_flag=bias,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=weight_mixture_config(),
            bias_config=bias_mixture_config() if bias else None,
        ),
    ).build()
    assert sum(owner is layer for owner in calls) == 1
    assert layer.weight_params is not None
    assert (layer.bias_params is not None) is bias
    assert (layer.adaptive_behaviour.bias_model is not None) is bias
    assert layer(torch.randn(2, 2)).shape == (2, 3)


@pytest.mark.parametrize("overrides", [{"input_dim": 4}, {"output_dim": 4}])
@pytest.mark.parametrize(
    "slot, config_factory",
    [("weight_config", weight_mixture_config), ("bias_config", bias_mixture_config)],
)
def test_mixture_cannot_disagree_with_owning_linear(overrides, slot, config_factory):
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveLinearLayerConfig,
        AdaptiveParameterAugmentationConfig,
    )

    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="match"):
        AdaptiveLinearLayerConfig(
            input_dim=2,
            output_dim=3,
            bias_flag=True,
            adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
                **{slot: config_factory(**overrides)}
            ),
        ).build()
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


def test_parametric_application_rejects_a_second_parameter_set_owner():
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.parametric import (
        AdaptiveRouterOptions,
        MatrixWeightsMixtureConfig,
        ParametricLayerConfig,
    )

    sampler = matrix_sampler_config()
    cfg = ParametricLayerConfig(
        input_dim=2,
        output_dim=3,
        weight_mixture_config=MatrixWeightsMixtureConfig(
            input_dim=2,
            output_dim=3,
            num_experts=3,
            top_k=2,
            weighted_parameters_flag=True,
        ),
        routing_initialization_mode=AdaptiveRouterOptions.SHARED_ROUTER,
        router_config=sampler.router_config,
        sampler_config=sampler,
        adaptive_augmentation_config=AdaptiveParameterAugmentationConfig(
            weight_config=weight_mixture_config()
        ),
    )
    with pytest.raises(ValueError, match="weight_config"):
        cfg.build()


def test_adaptive_and_parametric_matrix_implementations_are_separate():
    from dataclasses import fields

    from emperor import parametric
    from emperor.augmentations import adaptive_parameters
    from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig

    expected = {"input_dim", "output_dim", "num_experts", "model_config"}
    assert expected <= {field.name for field in fields(MatrixWeightsMixtureConfig)}
    assert "clip_parameter_option" not in {
        field.name for field in fields(MatrixWeightsMixtureConfig)
    }
    assert all(
        field.default is None and field.metadata["help"]
        for field in fields(MatrixWeightsMixtureConfig)
    )
    for name in (
        "MatrixWeightsMixtureConfig",
        "MatrixBiasMixtureConfig",
        "MatrixWeightsMixture",
        "MatrixBiasMixture",
    ):
        adaptive = getattr(adaptive_parameters, name)
        external = getattr(parametric, name)
        assert adaptive is not external
        assert adaptive.__module__.startswith(
            "emperor.augmentations.adaptive_parameters."
        )
        assert external.__module__.startswith("emperor.parametric._mixtures.")
