"""Numerical contracts for contextual rank modulation and complete parameter sets."""

from dataclasses import fields

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterAugmentationConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    ExponentialDecayConfig,
    LinearDecayConfig,
    LowRankFactorSourceOptions,
    MultiplicativeDecayConfig,
)
from emperor.augmentations.adaptive_parameters._normalization.options import (
    WeightNormalizationOptions,
)
from emperor.layers import Layer, LayerStack
from support.adaptive_generation import modulated_config
from support.adaptive_grouping import linear_stack_config


def test_shared_factors_with_identity_coefficients_add_to_base():
    shared = LowRankFactorSourceOptions.SHARED_PARAMETER
    model = modulated_config(factor_source=shared).build().double()
    with torch.no_grad():
        coefficient_output = model.coefficient_model[-1].model
        coefficient_output.weight_params.zero_()
        coefficient_output.bias_params.fill_(1.0)
    inputs = torch.tensor([[1.0, 2.0, 3.0], [2.0, -1.0, 0.0]], dtype=torch.float64)
    base = torch.arange(6, dtype=torch.float64).reshape(3, 2).requires_grad_()
    expected_update = model.input_factor @ model.output_factor
    actual = model(base, inputs)
    torch.testing.assert_close(actual, (base + expected_update).expand(2, -1, -1))
    actual.square().sum().backward()
    assert model.input_factor.grad.abs().sum() > 0
    assert model.output_factor.grad.abs().sum() > 0
    assert base.grad.abs().sum() > 0


def test_shared_generated_factors_run_once_and_use_a_separate_coefficient_model():
    model = modulated_config(
        input_dim=2, output_dim=2, share_generator_flag=True
    ).build()
    assert model.share_generator_flag is True
    assert model.factor_source is LowRankFactorSourceOptions.GENERATED
    assert not set(model.model.parameters()) & set(model.coefficient_model.parameters())
    assert tuple(dict(model.named_children())) == ("model", "coefficient_model")
    mapping = model.model.model[0].model
    coefficient_output = model.coefficient_model[-1].model
    with torch.no_grad():
        mapping.weight_params.copy_(torch.stack([torch.eye(2), -torch.eye(2)]))
        mapping.bias_params.copy_(torch.tensor([[0.0, 0.0], [3.0, 0.0]]))
        coefficient_output.weight_params.zero_()
        coefficient_output.bias_params.copy_(torch.tensor([3.0, -2.0]))

    context = torch.tensor([[1.0, 2.0]])
    base = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    observed_shapes = []
    with model.model.register_forward_hook(
        lambda _module, _args, output: observed_shapes.append(tuple(output.shape))
    ):
        actual = model(base, context)

    # Multiply the outer products of [1, 2] and [2, -2] by 3 and -2, respectively.
    expected_update = torch.tensor([[[-5.0, 14.0], [14.0, 4.0]]])
    torch.testing.assert_close(actual, base + expected_update, rtol=0, atol=0)
    assert observed_shapes == [(1, 2, 2)]


@pytest.mark.parametrize("sides", [("input",), ("output",), ("input", "output")])
def test_shared_generated_factors_accept_one_or_equal_explicit_configs(sides):
    factor_configs = {
        f"{side}_factor_model_config": linear_stack_config(3, 5) for side in sides
    }
    model = modulated_config(
        output_dim=3,
        share_generator_flag=True,
        model_config=None,
        coefficient_model_config=linear_stack_config(3, 4),
        **factor_configs,
    ).build()
    assert model.model.model_config.hidden_dim == 5
    assert model.coefficient_model.hidden_dim == 4
    assert model.coefficient_model.output_dim == 2


def test_shared_generated_factors_reject_rectangular_resolved_dimensions():
    config = modulated_config(output_dim=3, share_generator_flag=True)
    with pytest.raises(ValueError, match="input_dim == output_dim"):
        config.build(DiagonallyModulatedLowRankDynamicWeightConfig(output_dim=2))


@pytest.mark.parametrize("flag,error", [(None, ValueError), (0, TypeError)])
def test_modulated_low_rank_requires_a_boolean_share_generator_flag(flag, error):
    with pytest.raises(error, match="share_generator_flag"):
        modulated_config(share_generator_flag=flag).build()


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
@pytest.mark.parametrize("explicit_none", [False, True], ids=["omitted", "none"])
@pytest.mark.parametrize(
    "required_field",
    ["factor_source", "coefficient_model_config"],
)
def test_modulated_low_rank_requires_factor_source_and_coefficient_config(
    required_field, explicit_none, nested
):
    valid = modulated_config()
    values = {
        field.name: getattr(valid, field.name)
        for field in fields(valid)
        if field.name != required_field
    }
    if explicit_none:
        values[required_field] = None
    if nested:
        parent_generator = values.pop("model_config")
        values.pop("input_dim")
        values.pop("output_dim")
        config = AdaptiveParameterAugmentationConfig(
            input_dim=3,
            output_dim=2,
            grouping_config=None,
            model_config=parent_generator,
            weight_config=DiagonallyModulatedLowRankDynamicWeightConfig(**values),
        )
    else:
        config = DiagonallyModulatedLowRankDynamicWeightConfig(**values)

    with pytest.raises(ValueError) as error:
        config.build()
    assert str(error.value) == (
        f"{required_field} is required for DiagonallyModulatedLowRankDynamicWeightConfig, "
        "received None"
    )


def test_modulated_low_rank_keeps_required_values_through_partial_overrides():
    config = modulated_config()
    model = config.build(
        DiagonallyModulatedLowRankDynamicWeightConfig(generator_depth=3)
    )

    assert model.rank == model.coefficient_model.output_dim == 3
    assert model.cfg.factor_source is config.factor_source
    assert model.cfg.coefficient_model_config == config.coefficient_model_config
    assert model.cfg.input_factor_model_config is None
    assert model.cfg.output_factor_model_config is None
    assert config.generator_depth == 2


def test_shared_generator_rejects_learned_parameters():
    config = modulated_config(
        output_dim=3,
        share_generator_flag=True,
        factor_source=LowRankFactorSourceOptions.SHARED_PARAMETER,
    )
    with pytest.raises(ValueError, match="GENERATED"):
        config.build()


def test_shared_generated_factors_reject_conflicting_explicit_configs():
    config = modulated_config(
        output_dim=3,
        share_generator_flag=True,
        input_factor_model_config=linear_stack_config(3, 3),
        output_factor_model_config=linear_stack_config(3, 4),
    )
    with pytest.raises(
        ValueError, match="matching input and output factor model configs"
    ):
        config.build()


@pytest.mark.parametrize("factor_source", list(LowRankFactorSourceOptions))
def test_factor_sources_match_dense_diagonal_and_propagate_gradients(factor_source):
    model = modulated_config(factor_source=factor_source).build().double()
    with torch.no_grad():
        coefficient_output = model.coefficient_model[-1].model
        coefficient_output.weight_params.fill_(0.17)
        coefficient_output.bias_params.copy_(torch.tensor([-0.7, 1.3]))
    context = torch.tensor(
        [[1.0, -2.0, 0.5], [3.0, 0.25, -1.0]], dtype=torch.float64, requires_grad=True
    )
    base = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
    u = (
        model.input_model(context).transpose(1, 2)
        if model.input_model is not None
        else model.input_factor.expand(2, -1, -1)
    )
    v = (
        model.output_model(context)
        if model.output_model is not None
        else model.output_factor.expand(2, -1, -1)
    )
    d = Layer.run_model_from_hidden(model.coefficient_model, context).hidden
    expected = torch.stack([base + u[c] @ torch.diag(d[c]) @ v[c] for c in range(2)])
    actual = model(base, context)
    torch.testing.assert_close(actual, expected)
    differentiated = (
        context,
        base,
        *(
            p
            for name, p in model.named_parameters()
            if name
            not in (
                "normalization_policy.raw_scale",
                "normalization_policy.clamp_limit",
            )
        ),
    )
    actual_gradients = torch.autograd.grad(
        actual.square().sum(), differentiated, retain_graph=True
    )
    reference_gradients = torch.autograd.grad(
        expected.square().sum(), differentiated, retain_graph=True
    )
    for observed, reference in zip(actual_gradients, reference_gradients, strict=True):
        torch.testing.assert_close(observed, reference)
    actual.square().sum().backward()
    assert context.grad.abs().sum() > 0
    for name, parameter in model.named_parameters():
        if name in (
            "normalization_policy.raw_scale",
            "normalization_policy.clamp_limit",
        ):
            continue
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name
    generated = factor_source is LowRankFactorSourceOptions.GENERATED
    assert (model.input_factor is None) is generated
    assert (model.output_factor is None) is generated


def normalize_reference(values, option, raw_scale, limit):
    scale = (0.1 + torch.logaddexp(raw_scale, raw_scale.new_zeros(()))).reshape(
        1, -1, 1
    )
    if option is WeightNormalizationOptions.CLAMP:
        return values.clamp(-limit.abs(), limit.abs())
    if option is WeightNormalizationOptions.L2_SCALE:
        return values / values.norm(dim=-1, keepdim=True).clamp_min(1e-12) * scale
    if option is WeightNormalizationOptions.RMS:
        return (
            values / (values.square().mean(dim=-1, keepdim=True).sqrt() + 1e-8) * scale
        )
    if option is WeightNormalizationOptions.SOFT_CLAMP:
        return limit.abs() * (values / limit.abs()).tanh()
    if option is WeightNormalizationOptions.SOFTSIGN:
        return values / (1 + values.abs()) * scale
    if option is WeightNormalizationOptions.SIGMOID_SCALE:
        return (2 * values.sigmoid() - 1) * scale
    raise AssertionError(f"Missing normalization reference for {option!r}")


@pytest.mark.parametrize("factor_source", list(LowRankFactorSourceOptions))
@pytest.mark.parametrize("normalization", (None, *WeightNormalizationOptions))
@pytest.mark.parametrize("rank,contexts", [(1, 1), (2, 3)])
def test_normalization_precedes_rank_coefficients_on_feature_axes(
    factor_source, normalization, rank, contexts
):
    model = (
        modulated_config(
            factor_source=factor_source,
            normalization_option=normalization,
            generator_depth=rank,
        )
        .build()
        .double()
    )
    with torch.no_grad():
        coefficient_output = model.coefficient_model[-1].model
        coefficient_output.weight_params.zero_()
        coefficient_output.bias_params.copy_(
            torch.tensor([0.0] if rank == 1 else [-0.5, 1.7])
        )
        if model.normalization_policy is not None:
            model.normalization_policy.raw_scale.copy_(
                torch.tensor([-0.7] if rank == 1 else [-0.7, 1.7])
            )
    x = torch.randn(contexts, 3, dtype=torch.float64)
    base = torch.randn(3, 2, dtype=torch.float64)
    u = (
        model.input_model(x)
        if model.input_model is not None
        else model.input_factor.T.expand(contexts, -1, -1)
    )
    v = (
        model.output_model(x)
        if model.output_model is not None
        else model.output_factor.expand(contexts, -1, -1)
    )
    if normalization is None:
        assert model.normalization_policy is None
    else:
        u = normalize_reference(
            u,
            normalization,
            model.normalization_policy.raw_scale,
            model.normalization_policy.clamp_limit,
        )
        v = normalize_reference(
            v,
            normalization,
            model.normalization_policy.raw_scale,
            model.normalization_policy.clamp_limit,
        )
    d = coefficient_output.bias_params
    expected = torch.stack(
        [base + u[c].T @ torch.diag(d) @ v[c] for c in range(contexts)]
    )
    actual = model(base, x)
    torch.testing.assert_close(actual, expected)
    if normalization in (
        WeightNormalizationOptions.L2_SCALE,
        WeightNormalizationOptions.RMS,
        WeightNormalizationOptions.SIGMOID_SCALE,
        WeightNormalizationOptions.SOFTSIGN,
    ):
        raw_scale = model.normalization_policy.raw_scale
        actual_gradient = torch.autograd.grad(actual.square().sum(), raw_scale)[0]
        expected_gradient = torch.autograd.grad(expected.square().sum(), raw_scale)[0]
        torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize(
    "schedule",
    (None, ExponentialDecayConfig, LinearDecayConfig, MultiplicativeDecayConfig),
)
@pytest.mark.parametrize("normalization", (None, *WeightNormalizationOptions))
def test_identity_coefficients_match_original_low_rank_outputs_and_gradients(
    schedule, normalization
):
    from emperor.augmentations.adaptive_parameters import LowRankDynamicWeightConfig

    config = modulated_config(
        normalization_option=normalization,
        decay_config=(schedule(0.1) if schedule is not None else None),
    )
    current = config.build().double()
    with torch.no_grad():
        coefficient_output = current.coefficient_model[-1].model
        coefficient_output.weight_params.zero_()
        coefficient_output.bias_params.fill_(1.0)
    old = (
        LowRankDynamicWeightConfig(
            **{
                f.name: getattr(config, f.name)
                for f in fields(LowRankDynamicWeightConfig)
            }
        )
        .build()
        .double()
    )
    old.input_model.load_state_dict(current.input_model.state_dict())
    old.output_model.load_state_dict(current.output_model.state_dict())
    for training in (True, False):
        current.train(training)
        old.train(training)
        x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        base = torch.randn(3, 2, dtype=torch.float64, requires_grad=True)
        actual = current(base, x)
        expected = old(base, x)
        torch.testing.assert_close(actual, expected)
        actual_grads = torch.autograd.grad(actual.square().sum(), (x, base))
        expected_grads = torch.autograd.grad(expected.square().sum(), (x, base))
        for actual_grad, expected_grad in zip(
            actual_grads, expected_grads, strict=True
        ):
            torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize("factor_source", list(LowRankFactorSourceOptions))
def test_state_roundtrip_and_context_isolation(factor_source):
    cfg = modulated_config(factor_source=factor_source)
    model = cfg.build().double().eval()
    with torch.no_grad():
        model.coefficient_model[-1].model.weight_params.fill_(0.3)
    clone = cfg.build().double().eval()
    clone.load_state_dict(model.state_dict(), strict=True)
    x = torch.randn(3, 3, dtype=torch.float64)
    base = torch.randn(3, 2, dtype=torch.float64)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    expected = model(base, x)
    torch.testing.assert_close(clone(base, x), expected)
    perturbed = x.clone()
    perturbed[0] += 1
    actual = model(base, perturbed)
    torch.testing.assert_close(actual[1:], expected[1:], rtol=0, atol=0)
    assert not torch.equal(actual[0], expected[0])
    for key, value in before.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"factor_source": True},
        {"generator_depth": 0},
        {"coefficient_model_config": object()},
    ],
)
def test_invalid_modulated_sources_and_trunks_fail_before_parameter_initialization(
    overrides,
):
    rng = torch.get_rng_state().clone()
    with pytest.raises((TypeError, ValueError)):
        modulated_config(**overrides).build()
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


@pytest.mark.parametrize("side", ["input", "output"])
def test_learned_factors_reject_side_specific_generator_configs(side):
    config = modulated_config(
        factor_source=LowRankFactorSourceOptions.SHARED_PARAMETER,
        **{f"{side}_factor_model_config": linear_stack_config(3, 2)},
    )
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="SHARED_PARAMETER"):
        config.build()
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


@pytest.mark.parametrize("nested", [False, True], ids=["direct", "nested"])
def test_coefficient_hidden_width_is_required_before_parameter_initialization(nested):
    coefficient_config = linear_stack_config(3, 2)
    coefficient_config.hidden_dim = None
    weight_config = modulated_config(coefficient_model_config=coefficient_config)
    config = (
        AdaptiveParameterAugmentationConfig(
            input_dim=3, output_dim=2, weight_config=weight_config
        )
        if nested
        else weight_config
    )

    rng = torch.get_rng_state().clone()
    with pytest.raises(
        ValueError, match=r"coefficient_model_config\.hidden_dim is required"
    ):
        config.build()
    torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)


def test_coefficient_stack_preserves_supplied_configuration():
    from copy import deepcopy

    from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig

    for config_type in (
        MatrixWeightsMixtureConfig,
        DiagonallyModulatedLowRankDynamicWeightConfig,
    ):
        assert all(
            field.default is None and field.metadata["help"]
            for field in fields(config_type)
        )
    coefficient_config = linear_stack_config(3, 2)
    config = modulated_config(
        model_config=None,
        coefficient_model_config=coefficient_config,
        factor_source=LowRankFactorSourceOptions.SHARED_PARAMETER,
    )
    before = deepcopy(config)
    model = config.build().double()
    assert config == before
    assert model.coefficient_model.hidden_dim == 3
    assert model.coefficient_model.output_dim == 2
    assert model.input_model is None and model.output_model is None
    coefficient_output = model.coefficient_model[-1].model
    context = torch.randn(4, 3, dtype=torch.float64)
    coefficients = Layer.run_model_from_hidden(model.coefficient_model, context).hidden
    torch.testing.assert_close(
        coefficients,
        context @ coefficient_output.weight_params + coefficient_output.bias_params,
    )
    with torch.no_grad():
        coefficient_output.weight_params.zero_()
        coefficient_output.bias_params.copy_(torch.tensor([-2.0, 7.0]))
    torch.testing.assert_close(
        Layer.run_model_from_hidden(
            model.coefficient_model, torch.randn(4, 3, dtype=torch.float64)
        ).hidden,
        torch.tensor([[-2.0, 7.0]], dtype=torch.float64).expand(4, -1),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("num_layers", [1, 3])
@pytest.mark.parametrize("bias_flag", [False, True])
def test_coefficient_stack_directly_outputs_rank_using_configured_layers(
    num_layers, bias_flag
):
    from copy import deepcopy
    from dataclasses import replace

    coefficient_config = replace(
        linear_stack_config(3, 7), hidden_dim=5, num_layers=num_layers
    )
    coefficient_config.layer_config.layer_model_config.bias_flag = bias_flag
    original = deepcopy(coefficient_config)
    model = (
        modulated_config(
            coefficient_model_config=coefficient_config,
            factor_source=LowRankFactorSourceOptions.SHARED_PARAMETER,
        )
        .build()
        .double()
    )
    generator = model.coefficient_model
    assert isinstance(generator, LayerStack)
    assert coefficient_config == original
    assert len(generator) == num_layers
    assert generator.hidden_dim == coefficient_config.hidden_dim
    assert generator.output_dim == model.rank
    assert not hasattr(generator, "readout")

    context = torch.tensor(
        [[1.0, -2.0, 0.5], [3.0, 0.25, -1.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    expected = context
    for layer in generator:
        linear = layer.model
        assert (linear.bias_params is not None) is bias_flag
        expected = expected @ linear.weight_params
        if bias_flag:
            expected = expected + linear.bias_params
    actual = Layer.run_model_from_hidden(generator, context).hidden
    assert actual.shape == (2, model.rank)
    torch.testing.assert_close(actual, expected)
    parameters = (context, *generator.parameters())
    actual_gradients = torch.autograd.grad(actual.square().sum(), parameters)
    expected_gradients = torch.autograd.grad(expected.square().sum(), parameters)
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient)
        assert actual_gradient.abs().sum() > 0
