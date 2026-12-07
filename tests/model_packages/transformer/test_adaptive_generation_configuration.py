"""Package selection must reach real adaptive layers, including bank-only paths."""

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    BroadcastSumDynamicWeightConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    ExponentialDecayConfig,
    LinearDecayConfig,
    LowRankDynamicWeightConfig,
    LowRankFactorSourceOptions,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixtureConfig,
    MultiplicativeDecayConfig,
    WeightNormalizationOptions,
)
from models.catalog import model_package


@pytest.mark.parametrize(
    "package_name",
    ["transformer/linear_adaptive", "transformer/expert_linear_adaptive"],
)
def test_transformer_generation_options_preserve_path_precedence(package_name):
    package = model_package(package_name)
    overrides = dict(
        weight_option=DiagonallyModulatedLowRankDynamicWeightConfig,
        weight_factor_source=LowRankFactorSourceOptions.GENERATED,
        encoder_ff_adaptive_weight_factor_source=LowRankFactorSourceOptions.SHARED_PARAMETER,
        encoder_ff_adaptive_bias_option=MatrixBiasMixtureConfig,
        encoder_ff_adaptive_bias_mixture_num_experts=3,
        encoder_ff_adaptive_weight_coefficient_generator_stack_independent_flag=True,
        encoder_ff_adaptive_weight_coefficient_generator_stack_hidden_dim=5,
    )
    runtime = package.bind_runtime_defaults(overrides)
    options = runtime.encoder_feed_forward_adaptive_options
    assert options.weight_factor_source is LowRankFactorSourceOptions.SHARED_PARAMETER
    assert (
        runtime.decoder_feed_forward_adaptive_options.weight_factor_source
        is LowRankFactorSourceOptions.GENERATED
    )
    assert options.bias_mixture_num_experts == 3
    assert options.weight_coefficient_generator_stack_options.hidden_dim == 5


@pytest.mark.parametrize(
    "weight_option",
    [
        DiagonallyModulatedLowRankDynamicWeightConfig,
        MatrixWeightsMixtureConfig,
        BroadcastSumDynamicWeightConfig,
    ],
)
def test_linear_package_builds_bank_and_learned_factors_from_scalars(
    weight_option,
):
    from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig

    AdaptiveLinearLayer = AdaptiveLinearLayerConfig().registry_owner()
    from models.linears.linear_adaptive.config_builder import (
        LinearAdaptiveConfigBuilder,
    )

    package = model_package("linears/linear_adaptive")
    runtime = package.bind_runtime_defaults(
        dict(
            input_dim=2,
            hidden_dim=4,
            output_dim=3,
            weight_option_flag=True,
            weight_option=weight_option,
            weight_normalization_option=(
                WeightNormalizationOptions.SOFTSIGN
                if weight_option is BroadcastSumDynamicWeightConfig
                else None
            ),
            weight_mixture_num_experts=3,
            weight_decay_option=LinearDecayConfig,
            weight_decay_rate=0.25,
            weight_decay_warmup_batches=2,
            bias_decay_option=MultiplicativeDecayConfig,
            bias_decay_rate=0.5,
            bias_decay_warmup_batches=1,
            weight_factor_source=LowRankFactorSourceOptions.SHARED_PARAMETER,
            bias_option=MatrixBiasMixtureConfig,
            bias_option_flag=True,
            bias_mixture_num_experts=3,
            weight_coefficient_generator_stack_independent_flag=True,
            weight_coefficient_generator_stack_hidden_dim=5,
        )
    )
    configuration = LinearAdaptiveConfigBuilder(runtime=runtime).build()
    model = package.build_model(configuration)
    adaptive = [
        m
        for m in model.modules()
        if isinstance(m, AdaptiveLinearLayer) and m.adaptive_behaviour is not None
    ]
    assert adaptive
    assert any(
        isinstance(
            layer.adaptive_behaviour.bias_model,
            MatrixBiasMixtureConfig().registry_owner(),
        )
        for layer in adaptive
    )
    for layer in adaptive:
        if not isinstance(
            layer.adaptive_behaviour.bias_model,
            MatrixBiasMixtureConfig().registry_owner(),
        ):
            continue
        weights = layer.adaptive_behaviour.weight_model
        if weight_option is DiagonallyModulatedLowRankDynamicWeightConfig:
            assert weights.factor_source is LowRankFactorSourceOptions.SHARED_PARAMETER
            assert (
                weights.input_factor is not None and weights.output_factor is not None
            )
            assert weights.coefficient_model.hidden_dim == 5
            assert weights.coefficient_model.output_dim == weights.rank
        biases = layer.adaptive_behaviour.bias_model
        assert weights.cfg.decay_config == LinearDecayConfig(0.25, 2)
        assert biases.cfg.decay_config == MultiplicativeDecayConfig(0.5, 1)
        assert type(weights._decay_policy) is LinearDecayConfig().registry_owner()
        assert (
            type(biases._decay_policy) is MultiplicativeDecayConfig().registry_owner()
        )
        assert layer.weight_params is not None and layer.bias_params is not None
        output = layer(torch.randn(2, layer.input_dim))
        assert output.shape == (2, layer.output_dim)
        output.square().sum().backward()


@pytest.mark.parametrize(
    "key", ["transformer/linear_adaptive", "transformer/expert_linear_adaptive"]
)
@pytest.mark.parametrize(
    "weight_option",
    [
        MatrixWeightsMixtureConfig,
        DiagonallyModulatedLowRankDynamicWeightConfig,
        BroadcastSumDynamicWeightConfig,
    ],
)
def test_transformer_generators_build_forward_backward_inspection(key, weight_option):
    import importlib

    from emperor.augmentations.adaptive_parameters import AdaptiveLinearLayerConfig

    AdaptiveLinearLayer = AdaptiveLinearLayerConfig().registry_owner()
    from model_runtime.inspection import configuration_schema
    from model_runtime.packages import parse_config_value, serialize_config_value

    package = model_package(key)
    overrides = dict(
        batch_size=2,
        vocab_size=16,
        model_dim=4,
        source_sequence_length=2,
        target_sequence_length=2,
        encoder_num_layers=1,
        decoder_num_layers=1,
        attn_num_heads=2,
        ff_stack_hidden_dim=4,
        dropout_probability=0.0,
        weight_decay_option=LinearDecayConfig,
        weight_decay_rate=0.25,
        weight_decay_warmup_batches=2,
        bias_decay_option=MultiplicativeDecayConfig,
        bias_decay_rate=0.5,
        bias_decay_warmup_batches=1,
        weight_option_flag=True,
        diagonal_option_flag=False,
        mask_option_flag=False,
        weight_option=weight_option,
        weight_normalization_option=(
            WeightNormalizationOptions.SOFTSIGN
            if weight_option is BroadcastSumDynamicWeightConfig
            else None
        ),
        weight_mixture_num_experts=3,
        weight_factor_source=LowRankFactorSourceOptions.SHARED_PARAMETER,
        bias_option=MatrixBiasMixtureConfig,
        bias_option_flag=True,
        bias_mixture_num_experts=2,
        weight_coefficient_generator_stack_independent_flag=True,
        weight_coefficient_generator_stack_hidden_dim=5,
        bias_mixture_router_generator_stack_independent_flag=True,
        bias_mixture_router_generator_stack_hidden_dim=3,
    )
    configuration = package.build_configuration(config_overrides=overrides)
    model = package.build_model(configuration)
    layers = [
        m
        for m in model.modules()
        if isinstance(m, AdaptiveLinearLayer) and m.adaptive_behaviour is not None
    ]
    assert layers and all(
        m.weight_params is not None and m.bias_params is not None for m in layers
    )
    for layer in layers:
        weights = layer.adaptive_behaviour.weight_model
        biases = layer.adaptive_behaviour.bias_model
        assert weights.cfg.decay_config == LinearDecayConfig(0.25, 2)
        assert biases.cfg.decay_config == MultiplicativeDecayConfig(0.5, 1)
        assert type(weights._decay_policy) is LinearDecayConfig().registry_owner()
        assert (
            type(biases._decay_policy) is MultiplicativeDecayConfig().registry_owner()
        )
    assert all(
        isinstance(
            m.adaptive_behaviour.weight_model,
            weight_option().registry_owner(),
        )
        for m in layers
    )
    executed = set()
    output_handles = []

    def observe_backward_use(module, _inputs, output):
        if output.requires_grad:
            output_handles.append(
                output.register_hook(lambda _gradient: executed.add(module))
            )

    handles = [layer.register_forward_hook(observe_backward_use) for layer in layers]
    ids = torch.tensor([[2, 3], [2, 3]])
    output, loss = model(ids, ids)
    assert output.shape == (2, 2, 16) and torch.isfinite(output).all()
    for handle in handles:
        handle.remove()
    (output.square().mean() + loss).backward()
    assert all(
        m.adaptive_behaviour.bias_model.parameter_bank.grad is not None
        for m in executed
    )
    assert executed
    for handle in output_handles:
        handle.remove()
    config_module = importlib.import_module(
        "models." + key.replace("/", ".") + ".config"
    )
    schema = {field.key: field for field in configuration_schema(package).fields}
    for field, value in [
        ("WEIGHT_FACTOR_SOURCE", LowRankFactorSourceOptions.SHARED_PARAMETER),
        ("BIAS_OPTION", MatrixBiasMixtureConfig),
    ]:
        encoded = serialize_config_value(value)
        assert parse_config_value(config_module, field, encoded) is value
        assert encoded in schema[field].choices


@pytest.mark.parametrize(
    "key,prefix",
    [
        ("transformer/linear_adaptive", "projection_adaptive_"),
        ("transformer/expert_linear_adaptive", "attention_projection_adaptive_"),
    ],
)
@pytest.mark.parametrize(
    "weight_option",
    [
        BroadcastSumDynamicWeightConfig,
        LowRankDynamicWeightConfig,
        DiagonallyModulatedLowRankDynamicWeightConfig,
    ],
)
@pytest.mark.parametrize("scoped_normalization", (None, WeightNormalizationOptions.RMS))
def test_shared_generator_projection_selection_remains_local(
    key, prefix, weight_option, scoped_normalization
):
    package = model_package(key)
    runtime = package.bind_runtime_defaults(
        {
            "weight_option": LowRankDynamicWeightConfig,
            "weight_normalization_option": WeightNormalizationOptions.SOFTSIGN,
            prefix + "weight_option": weight_option,
            prefix + "weight_share_generator_flag": True,
            prefix + "weight_normalization_option": scoped_normalization,
            prefix + "generator_depth": 5,
            prefix + "weight_decay_option": ExponentialDecayConfig,
            prefix + "weight_decay_rate": 0.1,
        }
    )
    projection = getattr(runtime, prefix + "options")
    assert projection.weight_option is weight_option
    assert projection.weight_share_generator_flag is True
    assert projection.weight_normalization_option is scoped_normalization
    assert projection.generator_depth == 5
    assert projection.weight_decay_option is ExponentialDecayConfig
    assert projection.weight_decay_rate == 0.1
    assert (
        runtime.encoder_feed_forward_adaptive_options.weight_option
        is LowRankDynamicWeightConfig
    )
    assert (
        runtime.encoder_feed_forward_adaptive_options.weight_normalization_option
        is WeightNormalizationOptions.SOFTSIGN
    )
    assert (
        runtime.encoder_feed_forward_adaptive_options.weight_share_generator_flag
        is False
    )


def test_encoder_attention_expert_can_disable_inherited_weight_normalization():
    package = model_package("transformer/expert_linear_adaptive")
    runtime = package.bind_runtime_defaults(
        {
            "attention_expert_adaptive_weight_normalization_option": (
                WeightNormalizationOptions.SOFTSIGN
            ),
            "encoder_attn_expert_adaptive_weight_normalization_option": None,
        }
    )

    assert (
        runtime.encoder_attention_expert_adaptive_options.weight_normalization_option
        is None
    )
    assert (
        runtime.decoder_self_attention_expert_adaptive_options.weight_normalization_option
        is WeightNormalizationOptions.SOFTSIGN
    )
