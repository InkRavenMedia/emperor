"""Every adaptive package exposes usable generation and grouping settings."""

from copy import deepcopy
from dataclasses import fields, is_dataclass
from importlib import import_module

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
    AdaptiveParameterGroupingScopeOptions,
    AdaptiveParameterInputOrderOptions,
    AdditiveDynamicBiasConfig,
    AttentionGroupingConfig,
    BankExpansionFactorOptions,
    BroadcastSumDynamicWeightConfig,
    BroadcastSumMaskConfig,
    DiagonallyModulatedLowRankDynamicWeightConfig,
    HypernetworkDynamicWeightConfig,
    LayeredWeightedBankDynamicWeightConfig,
    LowRankDynamicWeightConfig,
    LowRankFactorSourceOptions,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixtureConfig,
    MeanGroupingConfig,
    MeanStdGroupingConfig,
    MultiplicativeDynamicBiasConfig,
    OuterProductDynamicWeightConfig,
    RMSGroupingConfig,
    SoftWeightedBankDynamicWeightConfig,
    SumGroupingConfig,
    TopSliceAxisMaskConfig,
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from emperor.layers import ActivationOptions, LayerConfig, LayerStackConfig
from model_runtime.inspection import configuration_schema
from model_runtime.packages import parse_config_value, serialize_config_value
from models._learned_grouping import GroupingModelOptions
from models.catalog import model_package
from models.config_overrides import parse_search_set
from support.adaptive_grouping_variants import grouping_model_config

PACKAGES = (
    "linears/linear_adaptive",
    "experts/linear_adaptive",
    "transformer/linear_adaptive",
    "transformer/expert_linear_adaptive",
    *(
        f"{family}/{backend}"
        for family in ("bert", "gpt", "vit", "neuron", "mlp_mixer")
        for backend in ("linear_adaptive", "expert_linear_adaptive")
    ),
)


def _augmentations(value):
    if isinstance(value, AdaptiveParameterAugmentationConfig):
        yield value
    elif is_dataclass(value) and not isinstance(value, type):
        for item in fields(value):
            yield from _augmentations(getattr(value, item.name))
    elif isinstance(value, dict):
        for item in value.values():
            yield from _augmentations(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _augmentations(item)


@pytest.mark.parametrize(
    "package_name", (*PACKAGES, "vit/expert_linear_adaptive_cluster")
)
@pytest.mark.parametrize(
    "bias_type", [AdditiveDynamicBiasConfig, MultiplicativeDynamicBiasConfig]
)
def test_bias_gate_package_choices_and_presets(package_name, bias_type):
    package = model_package(package_name)
    spec = package.runtime_defaults_spec
    choice_key = next(
        key
        for key in spec.supported_keys
        if key
        in (
            "BIAS_OPTION",
            "PROJECTION_ADAPTIVE_BIAS_OPTION",
            "ATTENTION_PROJECTION_ADAPTIVE_BIAS_OPTION",
        )
    )
    option_key = spec.model_parameter(choice_key)
    field = next(
        field
        for field in configuration_schema(package).fields
        if field.key == choice_key
    )
    option = bias_type(gate_activation=ActivationOptions.SOFTSIGN)
    selected = f"{bias_type.__name__}.SOFTSIGN"
    assert selected in field.choices
    assert spec.parse_overrides({choice_key: selected}) == {option_key: option}
    assert spec.serialize_overrides({choice_key: option}) == {choice_key: selected}
    assert parse_search_set(package, f"{choice_key}={selected}") == (
        option_key,
        [option],
    )
    custom = package.build_configuration(
        config_overrides={option_key: option, f"{option_key}_flag": True}
    )
    assert any(
        isinstance(augmentation.bias_config, bias_type)
        and augmentation.bias_config.gate_activation is ActivationOptions.SOFTSIGN
        for augmentation in _augmentations(custom)
    )

    if bias_type is AdditiveDynamicBiasConfig:
        raw_selector = "AdditiveDynamicBiasConfig"
        raw = AdditiveDynamicBiasConfig(gate_activation=ActivationOptions.DISABLED)
        assert raw_selector in field.choices
        assert spec.parse_overrides({choice_key: raw_selector}) == {option_key: raw}
        assert spec.serialize_overrides({choice_key: raw}) == {choice_key: raw_selector}
        preset = package.preset_type.__members__.get("ADDITIVE_BIAS")
        if preset is not None:
            biases = [
                augmentation.bias_config
                for augmentation in _augmentations(package.build_configuration(preset))
                if isinstance(augmentation.bias_config, AdditiveDynamicBiasConfig)
            ]
            assert biases and all(
                bias.gate_activation is ActivationOptions.DISABLED for bias in biases
            )
        return

    for preset_name, legacy_value, activation in (
        (
            "MULTIPLICATIVE_BIAS",
            "MultiplicativeDynamicBiasConfig",
            ActivationOptions.DISABLED,
        ),
        (
            "SIGMOID_GATED_BIAS",
            "SigmoidGatedDynamicBiasConfig",
            ActivationOptions.SIGMOID,
        ),
        ("TANH_GATED_BIAS", "TanhGatedDynamicBiasConfig", ActivationOptions.TANH),
    ):
        assert legacy_value not in field.choices
        legacy = spec.parse_overrides({choice_key: legacy_value})[option_key]
        if activation is ActivationOptions.DISABLED:
            assert legacy is MultiplicativeDynamicBiasConfig
        else:
            assert legacy == MultiplicativeDynamicBiasConfig(gate_activation=activation)
        preset = package.preset_type.__members__.get(preset_name)
        if preset is None:
            continue
        biases = [
            augmentation.bias_config
            for augmentation in _augmentations(package.build_configuration(preset))
            if isinstance(augmentation.bias_config, MultiplicativeDynamicBiasConfig)
        ]
        assert biases and all(bias.gate_activation is activation for bias in biases)


def test_callable_generation_records_keep_their_selected_mixture():
    from models.bert.linear_adaptive import (
        _adaptive_parameter_config_factory as parameters,
    )
    from models.bert.linear_adaptive._generation import (
        MixtureGenerationConfig,
        WeightGenerationConfig,
    )

    class CallableWeight(WeightGenerationConfig):
        def __call__(self):
            raise AssertionError("an existing weight generation record was invoked")

    class CallableMixture(MixtureGenerationConfig):
        def __call__(self):
            raise AssertionError("an existing bias generation record was invoked")

    mixture = CallableMixture(num_experts=3)
    weight = parameters.build_weight_config(
        MatrixWeightsMixtureConfig,
        generation=CallableWeight(num_experts=3),
        generator_depth=1,
        decay_option=None,
        decay_rate=0.0,
        decay_warmup_batches=0,
        normalization_option=None,
        normalization_position_option=WeightNormalizationPositionOptions.DISABLED,
        bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_ONE,
    )
    bias = parameters.build_bias_config(
        MatrixBiasMixtureConfig,
        generation=mixture,
        decay_option=None,
        decay_rate=0.0,
        decay_warmup_batches=0,
        bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_ONE,
    )
    assert weight.num_experts == 3
    assert bias.num_experts == 3


@pytest.mark.parametrize(
    ("package_name", "expected_width"),
    [
        ("linears/linear_adaptive", None),
        ("transformer/linear_adaptive", 0.75),
        ("transformer/expert_linear_adaptive", 0.75),
    ],
)
def test_custom_mask_preserves_package_constructor_defaults(
    package_name, expected_width
):
    class CustomMask(TopSliceAxisMaskConfig):
        pass

    configuration = model_package(package_name).build_configuration(
        config_overrides=dict(
            mask_option_flag=True,
            row_mask_option=CustomMask,
            mask_floor=0.25,
            mask_transition_width=0.75,
        )
    )
    masks = [
        augmentation.mask_config
        for augmentation in _augmentations(configuration)
        if isinstance(augmentation.mask_config, CustomMask)
    ]
    assert masks
    for mask in masks:
        assert mask.mask_floor == 0.25
        assert mask.mask_transition_width == expected_width


@pytest.mark.parametrize(
    "package_name",
    (
        "linears/linear_adaptive",
        "transformer/linear_adaptive",
        "transformer/expert_linear_adaptive",
    ),
)
def test_broadcast_sum_mask_builds_an_executable_adaptive_layer(package_name):
    package = model_package(package_name)
    overrides = package.runtime_defaults_spec.parse_overrides(
        {
            "mask_option_flag": True,
            "row_mask_option": "BroadcastSumMaskConfig",
            "mask_floor": 0.25,
        }
    )
    configuration = package.build_configuration(config_overrides=overrides)
    augmentation = next(
        augmentation
        for augmentation in _augmentations(configuration)
        if isinstance(augmentation.mask_config, BroadcastSumMaskConfig)
    )
    assert augmentation.mask_config.mask_floor == 0.25
    layer = AdaptiveLinearLayerConfig(
        input_dim=3,
        output_dim=2,
        bias_flag=True,
        adaptive_augmentation_config=augmentation,
    ).build()
    assert isinstance(
        layer.adaptive_behaviour.mask_model, BroadcastSumMaskConfig().registry_owner()
    )
    inputs = torch.randn(4, 3, requires_grad=True)
    outputs = layer(inputs)
    assert outputs.shape == (4, 2)
    outputs.square().sum().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


@pytest.mark.parametrize("package_name", PACKAGES)
@pytest.mark.parametrize(
    "weight_option",
    [
        LayeredWeightedBankDynamicWeightConfig,
        SoftWeightedBankDynamicWeightConfig,
        MatrixWeightsMixtureConfig,
    ],
)
@pytest.mark.parametrize("normalization", [None, *WeightNormalizationOptions])
def test_unsupported_weight_normalization_is_rejected_by_package_builders(
    package_name, weight_option, normalization
):
    package = model_package(package_name)
    overrides = dict(
        weight_option_flag=True,
        weight_option=weight_option,
        weight_normalization_option=normalization,
        weight_bank_expansion_factor=BankExpansionFactorOptions.FACTOR_OF_ONE,
        weight_mixture_num_experts=3,
    )
    if normalization is None:
        configuration = package.build_configuration(config_overrides=overrides)
        weights = [
            a.weight_config
            for a in _augmentations(configuration)
            if isinstance(a.weight_config, weight_option)
        ]
        assert weights and all(
            weight.normalization_config is None for weight in weights
        )
    else:
        with pytest.raises(
            ValueError, match=weight_option.__name__ + ".*does not support"
        ):
            package.build_configuration(config_overrides=overrides)


@pytest.mark.parametrize("package_name", PACKAGES)
@pytest.mark.parametrize(
    "weight_option",
    (
        MatrixWeightsMixtureConfig,
        DiagonallyModulatedLowRankDynamicWeightConfig,
        BroadcastSumDynamicWeightConfig,
    ),
)
def test_generation_settings_reach_executable_adaptive_layers(
    package_name, weight_option
):
    package = model_package(package_name)
    configuration = package.build_configuration(
        config_overrides=dict(
            weight_option_flag=True,
            weight_option=weight_option,
            weight_normalization_option=(
                WeightNormalizationOptions.SOFTSIGN
                if weight_option is BroadcastSumDynamicWeightConfig
                else None
            ),
            generator_depth=32,
            bias_option_flag=True,
            bias_option=MatrixBiasMixtureConfig,
            weight_mixture_num_experts=3,
            bias_mixture_num_experts=5,
            weight_mixture_router_generator_stack_independent_flag=True,
            weight_mixture_router_generator_stack_hidden_dim=7,
            bias_mixture_router_generator_stack_independent_flag=True,
            bias_mixture_router_generator_stack_hidden_dim=9,
            weight_factor_source=LowRankFactorSourceOptions.GENERATED,
            weight_input_factor_generator_stack_independent_flag=True,
            weight_input_factor_generator_stack_hidden_dim=6,
            weight_output_factor_generator_stack_independent_flag=True,
            weight_output_factor_generator_stack_hidden_dim=7,
            weight_coefficient_generator_stack_independent_flag=True,
            weight_coefficient_generator_stack_hidden_dim=5,
            adaptive_generator_stack_hidden_dim=8,
            adaptive_generator_stack_num_layers=1,
        )
    )
    augmentations = [
        augmentation
        for augmentation in _augmentations(configuration)
        if isinstance(augmentation.weight_config, weight_option)
    ]
    assert augmentations
    for augmentation in augmentations:
        weights = augmentation.weight_config
        biases = augmentation.bias_config
        assert isinstance(biases, MatrixBiasMixtureConfig)
        assert biases.num_experts == 5
        assert biases.model_config.hidden_dim == 9
        if weight_option is MatrixWeightsMixtureConfig:
            assert weights.num_experts == 3
            assert weights.model_config.hidden_dim == 7
            assert not hasattr(weights, "sampler_config")
        elif weight_option is DiagonallyModulatedLowRankDynamicWeightConfig:
            assert type(weights.generator_depth) is int
            assert weights.generator_depth == 32
            assert weights.factor_source is LowRankFactorSourceOptions.GENERATED
            assert weights.input_factor_model_config.hidden_dim == 6
            assert weights.output_factor_model_config.hidden_dim == 7
            assert weights.coefficient_model_config.hidden_dim == 5
        else:
            assert weights.generator_depth == 32
            assert (
                weights.normalization_config.normalization_option
                is WeightNormalizationOptions.SOFTSIGN
            )

    template_config = import_module(
        "models." + package_name.replace("/", ".") + "._adaptive_linear_template"
    ).AdaptiveLinearLayerTemplateConfig
    layer_config = template_config(
        input_dim=6,
        output_dim=4,
        bias_flag=True,
        adaptive_augmentation_config=deepcopy(augmentations[0]),
    )
    original_template = deepcopy(layer_config)
    layer = layer_config.build()
    inputs = torch.randn(6, 6, requires_grad=True)
    outputs = layer(inputs)
    assert outputs.shape == (6, 4)
    assert layer.weight_params is not None and layer.bias_params is not None
    outputs.square().sum().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    assert any(
        parameter.grad is not None
        for parameter in layer.adaptive_behaviour.parameters()
    )
    narrower_layer = layer_config.build(AdaptiveLinearLayerConfig(input_dim=5))
    assert narrower_layer(torch.ones(2, 5)).shape == (2, 4)
    for concrete_layer, expected_width in ((layer, 6), (narrower_layer, 5)):
        bias = concrete_layer.adaptive_behaviour.bias_model
        assert bias.model.input_dim == expected_width
        assert bias.model.output_dim == bias.cfg.num_experts
    assert layer_config == original_template
    bias_config = layer_config.adaptive_augmentation_config.bias_config
    bias_config.input_dim = 7
    rng_state = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="input_dim.*match"):
        layer_config.build()
    assert bias_config.input_dim == 7
    torch.testing.assert_close(torch.get_rng_state(), rng_state, rtol=0, atol=0)


@pytest.mark.parametrize("package_name", PACKAGES)
@pytest.mark.parametrize(
    "method,flat",
    (
        (SumGroupingConfig, False),
        (MeanGroupingConfig, False),
        (RMSGroupingConfig, False),
        (MeanStdGroupingConfig, False),
        (AttentionGroupingConfig, False),
        (MeanStdGroupingConfig, True),
        (AttentionGroupingConfig, True),
    ),
)
def test_grouping_summaries_can_generate_mixture_parameters(package_name, method, flat):
    overrides = dict(
        weight_option_flag=True,
        weight_option=MatrixWeightsMixtureConfig,
        weight_mixture_num_experts=3,
        grouping_scope=AdaptiveParameterGroupingScopeOptions.ROWS,
        chunk_size=4,
        grouping_method=method,
        adaptive_generator_stack_hidden_dim=8,
        adaptive_generator_stack_num_layers=1,
    )
    if flat:
        overrides.update(
            grouping_model_option=GroupingModelOptions.LINEAR,
            grouping_model_bias_flag=False,
        )
        if method is AttentionGroupingConfig:
            overrides["grouping_attention_hidden_dim"] = 7
    elif method in (MeanStdGroupingConfig, AttentionGroupingConfig):
        overrides["grouping_model_config"] = grouping_model_config(method)
    configuration = model_package(package_name).build_configuration(
        config_overrides=overrides
    )
    augmentations = [
        augmentation
        for augmentation in _augmentations(configuration)
        if isinstance(augmentation.weight_config, MatrixWeightsMixtureConfig)
    ]
    assert augmentations
    assert all(
        isinstance(augmentation.grouping_config, method)
        for augmentation in augmentations
    )
    if flat:
        scorer = augmentations[0].grouping_config.model_config
        if method is AttentionGroupingConfig:
            assert isinstance(scorer, LayerStackConfig)
            assert scorer.hidden_dim == 7
            scorer = scorer.layer_config
        assert isinstance(scorer, LayerConfig)
        assert scorer.layer_model_config.bias_flag is False
    template_config = import_module(
        "models." + package_name.replace("/", ".") + "._adaptive_linear_template"
    ).AdaptiveLinearLayerTemplateConfig
    layer_config = template_config(
        input_dim=6,
        output_dim=4,
        bias_flag=True,
        adaptive_augmentation_config=deepcopy(augmentations[0]),
    )
    layer = layer_config.build()
    inputs = torch.randn(7, 6, requires_grad=True)
    outputs = layer(inputs)
    assert outputs.shape == (7, 4)
    outputs.square().sum().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


@pytest.mark.parametrize(
    "package_name", (*PACKAGES, "vit/expert_linear_adaptive_cluster")
)
def test_new_options_are_visible_in_configuration_schema(package_name):
    package = model_package(package_name)
    schema = {
        field.key.lower(): field for field in configuration_schema(package).fields
    }
    assert not any(
        key.endswith(
            (
                "bias_mixture_top_k",
                "bias_mixture_normalize_probabilities_flag",
                "weight_input_factor_source",
                "weight_output_factor_source",
            )
        )
        for key in schema
    )
    for key in (
        "weight_mixture_num_experts",
        "weight_share_generator_flag",
        "bias_mixture_num_experts",
        "bias_mixture_router_generator_stack_hidden_dim",
        "weight_factor_source",
        "weight_coefficient_generator_stack_independent_flag",
        "grouping_scope",
        "chunk_size",
        "grouping_method",
        "grouping_model_config",
        "grouping_model_option",
        "grouping_model_bias_flag",
    ):
        assert key in schema
    config_module = import_module(
        "models." + package_name.replace("/", ".") + ".config"
    )
    assert not schema["generator_depth"].choices
    parsed_depth = parse_config_value(config_module, "GENERATOR_DEPTH", "32")
    assert type(parsed_depth) is int
    assert parsed_depth == 32
    for key, value in (
        ("weight_option", MatrixWeightsMixtureConfig),
        ("weight_option", DiagonallyModulatedLowRankDynamicWeightConfig),
        ("weight_option", BroadcastSumDynamicWeightConfig),
        ("weight_normalization_option", WeightNormalizationOptions.SOFTSIGN),
        (
            "weight_normalization_position_option",
            WeightNormalizationPositionOptions.AFTER_DEPTH_SUM,
        ),
        ("bias_option", MatrixBiasMixtureConfig),
        ("weight_factor_source", LowRankFactorSourceOptions.SHARED_PARAMETER),
        ("grouping_method", AttentionGroupingConfig),
        ("grouping_model_option", GroupingModelOptions.LINEAR),
    ):
        serialized = serialize_config_value(value)
        assert serialized in schema[key].choices
        assert parse_config_value(config_module, key.upper(), serialized) is value
    for key, field in schema.items():
        if not (key == "weight_option" or key.endswith("_weight_option")):
            continue
        for weight_type in (
            BroadcastSumDynamicWeightConfig,
            DiagonallyModulatedLowRankDynamicWeightConfig,
            HypernetworkDynamicWeightConfig,
            LayeredWeightedBankDynamicWeightConfig,
            LowRankDynamicWeightConfig,
            MatrixWeightsMixtureConfig,
            OuterProductDynamicWeightConfig,
            SoftWeightedBankDynamicWeightConfig,
        ):
            serialized = serialize_config_value(weight_type)
            assert serialized in field.choices, key
            assert (
                parse_config_value(config_module, key.upper(), serialized)
                is weight_type
            )
            assert parse_search_set(package, f"{key}={serialized}") == (
                key,
                [weight_type],
            )
        share_flag_key = key.removesuffix("_option") + "_share_generator_flag"
        assert share_flag_key in schema
        assert parse_config_value(config_module, share_flag_key.upper(), "true") is True
        assert (
            parse_config_value(config_module, share_flag_key.upper(), "false") is False
        )
        assert parse_search_set(package, f"{share_flag_key}=false,true") == (
            share_flag_key,
            [False, True],
        )


@pytest.mark.parametrize(
    "legacy_option, share_generator",
    [
        ("SingleModelDynamicWeightConfig", True),
        ("DualModelDynamicWeightConfig", False),
    ],
)
def test_legacy_weight_overrides_resolve_to_one_option(legacy_option, share_generator):
    spec = model_package("transformer/linear_adaptive").runtime_defaults_spec
    option = "encoder_attn_adaptive_weight_option"
    flag = "encoder_attn_adaptive_weight_share_generator_flag"
    assert spec.parse_overrides({option: legacy_option}) == {
        option: OuterProductDynamicWeightConfig,
        flag: share_generator,
    }
    assert spec.serialize_overrides(
        {option: legacy_option, flag: not share_generator}
    ) == {
        option.upper(): "OuterProductDynamicWeightConfig",
        flag.upper(): not share_generator,
    }


@pytest.mark.parametrize("package_name", PACKAGES)
@pytest.mark.parametrize("learnable", [False, True])
def test_after_depth_sum_reaches_native_adaptive_layers(package_name, learnable):
    configuration = model_package(package_name).build_configuration(
        config_overrides=dict(
            weight_option_flag=True,
            weight_option=OuterProductDynamicWeightConfig,
            weight_normalization_option=WeightNormalizationOptions.SOFTSIGN,
            weight_normalization_position_option=WeightNormalizationPositionOptions.AFTER_DEPTH_SUM,
            weight_normalization_learnable_scale_flag=learnable,
            generator_depth=3,
            adaptive_generator_stack_hidden_dim=4,
            adaptive_generator_stack_num_layers=1,
        )
    )
    augmentations = [
        a
        for a in _augmentations(configuration)
        if isinstance(a.weight_config, OuterProductDynamicWeightConfig)
    ]
    assert augmentations
    assert all(
        a.weight_config.normalization_config.normalization_position_option
        is WeightNormalizationPositionOptions.AFTER_DEPTH_SUM
        for a in augmentations
    )
    template = import_module(
        "models." + package_name.replace("/", ".") + "._adaptive_linear_template"
    ).AdaptiveLinearLayerTemplateConfig
    layer_config = template(
        input_dim=3,
        output_dim=4,
        bias_flag=False,
        adaptive_augmentation_config=deepcopy(augmentations[0]),
    )
    if learnable:
        with pytest.raises(ValueError, match="must be False for AFTER_DEPTH_SUM"):
            layer_config.build()
        return
    layer = layer_config.build()
    assert layer.adaptive_behaviour.weight_model.normalization_policy.raw_scale is None
    assert layer.adaptive_behaviour.weight_model.normalization_policy.scale is None
    observed_shapes = []
    handle = layer.adaptive_behaviour.weight_model.normalization_policy.register_forward_hook(
        lambda _module, args, _output: observed_shapes.append(tuple(args[0].shape))
    )
    inputs = torch.randn(2, 3, requires_grad=True)
    try:
        output = layer(inputs)
    finally:
        handle.remove()
    assert observed_shapes == [(2, 3, 4)]
    assert output.shape == (2, 4)
    output.square().sum().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


@pytest.mark.parametrize(
    "package_name", (*PACKAGES, "vit/expert_linear_adaptive_cluster")
)
@pytest.mark.parametrize(
    ("weight_option", "share_generator"),
    [
        (OuterProductDynamicWeightConfig, True),
        (OuterProductDynamicWeightConfig, False),
        (BroadcastSumDynamicWeightConfig, True),
        (BroadcastSumDynamicWeightConfig, False),
        (LowRankDynamicWeightConfig, True),
        (LowRankDynamicWeightConfig, False),
        (DiagonallyModulatedLowRankDynamicWeightConfig, True),
        (DiagonallyModulatedLowRankDynamicWeightConfig, False),
        (HypernetworkDynamicWeightConfig, False),
    ],
)
@pytest.mark.parametrize("learnable", [None, False, True])
def test_normalization_scale_flag_reaches_native_layers(
    package_name, weight_option, share_generator, learnable
):
    overrides = dict(
        weight_option_flag=True,
        weight_option=weight_option,
        weight_normalization_option=WeightNormalizationOptions.SOFTSIGN,
        weight_normalization_position_option=WeightNormalizationPositionOptions.AFTER_OUTER_PRODUCT,
        generator_depth=2,
        adaptive_generator_stack_hidden_dim=4,
        adaptive_generator_stack_num_layers=1,
    )
    supports_sharing = weight_option in (
        OuterProductDynamicWeightConfig,
        BroadcastSumDynamicWeightConfig,
        LowRankDynamicWeightConfig,
        DiagonallyModulatedLowRankDynamicWeightConfig,
    )
    if supports_sharing:
        overrides["weight_share_generator_flag"] = share_generator
    if weight_option is DiagonallyModulatedLowRankDynamicWeightConfig:
        overrides.update(
            weight_coefficient_generator_stack_independent_flag=True,
            weight_coefficient_generator_stack_hidden_dim=5,
        )
        if share_generator:
            overrides.update(
                weight_output_factor_generator_stack_independent_flag=True,
                weight_output_factor_generator_stack_hidden_dim=7,
            )
    if learnable is not None:
        overrides["weight_normalization_learnable_scale_flag"] = learnable
    configuration = model_package(package_name).build_configuration(
        config_overrides=overrides
    )
    augmentations = [
        a
        for a in _augmentations(configuration)
        if isinstance(a.weight_config, weight_option)
    ]
    assert augmentations
    if supports_sharing:
        assert all(
            a.weight_config.share_generator_flag is share_generator
            for a in augmentations
        )
    enabled = learnable is True
    assert all(
        a.weight_config.normalization_config.normalization_learnable_scale_flag
        is enabled
        for a in augmentations
    )
    template = import_module(
        "models." + package_name.replace("/", ".") + "._adaptive_linear_template"
    ).AdaptiveLinearLayerTemplateConfig
    output_dim = 3 if share_generator else 4
    layer = template(
        input_dim=3,
        output_dim=output_dim,
        bias_flag=False,
        adaptive_augmentation_config=deepcopy(augmentations[0]),
    ).build()
    weight_model = layer.adaptive_behaviour.weight_model
    if weight_option in (BroadcastSumDynamicWeightConfig, LowRankDynamicWeightConfig):
        assert (
            weight_model.cfg.normalization_config.normalization_position_option
            is WeightNormalizationPositionOptions.DISABLED
        )
        if share_generator:
            assert weight_model.model.output_dim == 3
        else:
            assert weight_model.input_model is not weight_model.output_model
            assert weight_model.input_model.output_dim == 3
            assert weight_model.output_model.output_dim == 4
    elif weight_option is DiagonallyModulatedLowRankDynamicWeightConfig:
        assert weight_model.factor_source is LowRankFactorSourceOptions.GENERATED
        assert weight_model.coefficient_model.output_dim == weight_model.rank
        assert weight_model.coefficient_model.hidden_dim == 5
        if share_generator:
            assert weight_model.model.model_config.hidden_dim == 7
            assert weight_model.model.model is not weight_model.coefficient_model
    policy = weight_model.normalization_policy
    assert policy.raw_scale.shape == (
        layer.adaptive_behaviour.weight_model.generator_depth,
    )
    torch.testing.assert_close(policy.scale, torch.ones_like(policy.raw_scale))
    assert policy.raw_scale.requires_grad is enabled
    assert policy.clamp_limit.requires_grad is enabled
    output = layer(torch.randn(2, 3, requires_grad=True))
    assert output.shape == (2, output_dim)
    output.square().sum().backward()
    if enabled:
        assert (
            policy.raw_scale.grad is not None
            and torch.isfinite(policy.raw_scale.grad).all()
        )
    else:
        assert policy.raw_scale.grad is None


@pytest.mark.parametrize(
    "package_name", (*PACKAGES, "vit/expert_linear_adaptive_cluster")
)
@pytest.mark.parametrize("independent_weight_stack", (False, True))
def test_modulated_low_rank_packages_author_required_generator_settings(
    package_name, independent_weight_stack
):
    configuration = model_package(package_name).build_configuration(
        config_overrides=dict(
            weight_option_flag=True,
            weight_option=DiagonallyModulatedLowRankDynamicWeightConfig,
            adaptive_generator_stack_hidden_dim=5,
            weight_generator_stack_independent_flag=independent_weight_stack,
            weight_generator_stack_hidden_dim=7,
        )
    )
    augmentations = [
        augmentation
        for augmentation in _augmentations(configuration)
        if isinstance(
            augmentation.weight_config, DiagonallyModulatedLowRankDynamicWeightConfig
        )
    ]
    assert augmentations
    for augmentation in augmentations:
        weights = augmentation.weight_config
        assert weights.factor_source is LowRankFactorSourceOptions.GENERATED
        expected_generator = (
            weights.model_config
            if independent_weight_stack
            else augmentation.model_config
        )
        assert weights.coefficient_model_config == expected_generator
        assert weights.coefficient_model_config.hidden_dim == (
            7 if independent_weight_stack else 5
        )


@pytest.mark.parametrize("package_name", PACKAGES)
def test_broadcast_sum_requires_package_normalization(package_name):
    configuration = model_package(package_name).build_configuration(
        config_overrides=dict(
            weight_option_flag=True,
            weight_option=BroadcastSumDynamicWeightConfig,
            weight_normalization_option=None,
        )
    )
    augmentation = next(
        value
        for value in _augmentations(configuration)
        if isinstance(value.weight_config, BroadcastSumDynamicWeightConfig)
    )
    template = import_module(
        "models." + package_name.replace("/", ".") + "._adaptive_linear_template"
    ).AdaptiveLinearLayerTemplateConfig
    with pytest.raises(ValueError, match="requires normalization_config"):
        template(
            input_dim=6,
            output_dim=4,
            bias_flag=False,
            adaptive_augmentation_config=deepcopy(augmentation),
        ).build()


@pytest.mark.parametrize("package_name", PACKAGES)
@pytest.mark.parametrize("method", (AttentionGroupingConfig, MeanStdGroupingConfig))
def test_learned_grouping_requires_its_model_configuration(package_name, method):
    with pytest.raises(ValueError, match="model_config"):
        model_package(package_name).build_configuration(
            config_overrides=dict(
                grouping_scope=AdaptiveParameterGroupingScopeOptions.ROWS,
                chunk_size=3,
                grouping_method=method,
            )
        )


@pytest.mark.parametrize("package_name", PACKAGES)
def test_independent_coefficients_inherit_the_weight_generator_defaults(package_name):
    configuration = model_package(package_name).build_configuration(
        config_overrides=dict(
            weight_option_flag=True,
            weight_option=DiagonallyModulatedLowRankDynamicWeightConfig,
            adaptive_generator_stack_hidden_dim=8,
            weight_generator_stack_independent_flag=True,
            weight_generator_stack_hidden_dim=11,
            weight_coefficient_generator_stack_independent_flag=True,
        )
    )
    weights = [
        augmentation.weight_config
        for augmentation in _augmentations(configuration)
        if isinstance(
            augmentation.weight_config, DiagonallyModulatedLowRankDynamicWeightConfig
        )
    ]
    assert weights
    assert all(weight.coefficient_model_config.hidden_dim == 11 for weight in weights)


@pytest.mark.parametrize(
    "package_name,prefix",
    [
        *(
            (f"{family}/linear_adaptive", prefix)
            for family in ("bert", "gpt", "vit")
            for prefix in ("attn_", "ff_")
        ),
        *(
            (f"{family}/expert_linear_adaptive", "router_")
            for family in ("bert", "gpt", "vit", "neuron")
        ),
        ("vit/expert_linear_adaptive_cluster", "router_"),
        *(
            ("experts/linear_adaptive", prefix)
            for prefix in ("router_", "input_layer_", "output_layer_")
        ),
        *(
            ("linears/linear_adaptive", prefix)
            for prefix in ("input_layer_", "output_layer_")
        ),
        *(
            ("neuron/linear_adaptive", prefix)
            for prefix in ("input_layer_", "output_layer_")
        ),
        *(
            ("neuron/expert_linear_adaptive", prefix)
            for prefix in ("input_layer_", "output_layer_")
        ),
    ],
)
@pytest.mark.parametrize(
    "weight_option,scoped_normalization",
    [
        (MatrixWeightsMixtureConfig, None),
        (BroadcastSumDynamicWeightConfig, WeightNormalizationOptions.RMS),
        (LowRankDynamicWeightConfig, None),
    ],
)
def test_role_generation_and_grouping_overrides_remain_local(
    package_name, prefix, weight_option, scoped_normalization
):
    overrides = dict(
        weight_option_flag=True,
        weight_option=weight_option,
        weight_normalization_option=(
            WeightNormalizationOptions.SOFTSIGN
            if weight_option is not MatrixWeightsMixtureConfig
            else None
        ),
        weight_normalization_learnable_scale_flag=True,
        generator_depth=2,
        weight_mixture_num_experts=3,
    )
    overrides.update(
        {
            prefix + key: value
            for key, value in dict(
                weight_option=weight_option,
                weight_normalization_option=scoped_normalization,
                weight_normalization_learnable_scale_flag=False,
                generator_depth=5,
                weight_mixture_num_experts=5,
                grouping_scope=AdaptiveParameterGroupingScopeOptions.ROWS,
                grouping_method=MeanGroupingConfig,
                chunk_size=3,
            ).items()
        }
    )
    if prefix not in ("input_layer_", "output_layer_"):
        overrides[prefix + "weight_option_flag"] = True
    if weight_option is not MatrixWeightsMixtureConfig:
        overrides[prefix + "weight_share_generator_flag"] = True
    configuration = model_package(package_name).build_configuration(
        config_overrides=overrides
    )
    weights = [
        augmentation
        for augmentation in _augmentations(configuration)
        if isinstance(augmentation.weight_config, weight_option)
    ]
    distinction = (
        "num_experts"
        if weight_option is MatrixWeightsMixtureConfig
        else "generator_depth"
    )
    selected = [
        augmentation
        for augmentation in weights
        if getattr(augmentation.weight_config, distinction) == 5
    ]
    assert selected
    assert all(
        isinstance(augmentation.grouping_config, MeanGroupingConfig)
        for augmentation in selected
    )
    inherited = [
        augmentation
        for augmentation in weights
        if getattr(augmentation.weight_config, distinction)
        == (3 if weight_option is MatrixWeightsMixtureConfig else 2)
    ]
    assert inherited
    assert all(augmentation.grouping_config is None for augmentation in inherited)
    if weight_option is not MatrixWeightsMixtureConfig:
        assert all(a.weight_config.share_generator_flag is True for a in selected)
        assert all(a.weight_config.share_generator_flag is False for a in inherited)
        if scoped_normalization is None:
            assert all(a.weight_config.normalization_config is None for a in selected)
        else:
            assert all(
                a.weight_config.normalization_config.normalization_learnable_scale_flag
                is False
                for a in selected
            )
            assert all(
                a.weight_config.normalization_config.normalization_option
                is scoped_normalization
                for a in selected
            )
        assert all(
            a.weight_config.normalization_config.normalization_learnable_scale_flag
            is True
            for a in inherited
        )
        assert all(
            a.weight_config.normalization_config.normalization_option
            is WeightNormalizationOptions.SOFTSIGN
            for a in inherited
        )
    else:
        assert all(a.weight_config.normalization_config is None for a in weights)
        with pytest.raises(
            ValueError, match="MatrixWeightsMixtureConfig does not support"
        ):
            model_package(package_name).build_configuration(
                config_overrides=overrides
                | {
                    prefix
                    + "weight_normalization_option": WeightNormalizationOptions.SOFTSIGN
                }
            )


@pytest.mark.parametrize(
    "package_name",
    [name for name in PACKAGES if not name.startswith(("linears/", "transformer/"))],
)
@pytest.mark.parametrize(
    "weight_option",
    (
        MatrixWeightsMixtureConfig,
        DiagonallyModulatedLowRankDynamicWeightConfig,
        BroadcastSumDynamicWeightConfig,
    ),
)
@pytest.mark.parametrize("grouped", (False, True))
def test_complete_models_run_with_new_parameter_generators(
    package_name, weight_option, grouped
):
    family = package_name.split("/")[0]
    config_module = import_module(
        "models." + package_name.replace("/", ".") + ".config"
    )
    dimensions = dict(
        batch_size=2,
        input_dim=6,
        output_dim=4,
        hidden_dim=8,
        sequence_length=4,
        stack_num_layers=1,
        stack_dropout_probability=0.0,
        attn_num_heads=2,
        submodule_stack_hidden_dim=8,
        submodule_stack_num_layers=1,
        expert_stack_hidden_dim=8,
        expert_stack_num_layers=1,
        router_stack_hidden_dim=8,
        router_stack_num_layers=1,
        num_experts=3,
        top_k=2,
        cluster_initial_x_axis_total_neurons=1,
        cluster_initial_y_axis_total_neurons=1,
        cluster_initial_z_axis_total_neurons=1,
        cluster_max_steps=1,
        token_mixer_stack_hidden_dim=6,
        token_mixer_num_layers=2,
        channel_mixer_stack_hidden_dim=8,
        channel_mixer_num_layers=2,
    )
    if family in ("bert", "gpt"):
        dimensions.update(input_dim=16, output_dim=16)
        inputs = torch.randint(1, 16, (2, 4))
    elif family in ("vit", "mlp_mixer"):
        dimensions.update(
            input_dim=64, image_height=8, image_patch_size=4, input_channels=1
        )
        inputs = torch.randn(2, 1, 8, 8)
    else:
        inputs = torch.randn(2, 6)
    overrides = {
        name: value
        for name, value in dimensions.items()
        if hasattr(config_module, name.upper())
    }
    overrides.update(
        weight_option_flag=True,
        weight_option=weight_option,
        weight_normalization_option=(
            WeightNormalizationOptions.SOFTSIGN
            if weight_option is BroadcastSumDynamicWeightConfig
            else None
        ),
        bias_option_flag=True,
        bias_option=MatrixBiasMixtureConfig,
        weight_mixture_num_experts=3,
        bias_mixture_num_experts=3,
        weight_factor_source=LowRankFactorSourceOptions.SHARED_PARAMETER,
        adaptive_generator_stack_hidden_dim=8,
        adaptive_generator_stack_num_layers=1,
        weight_coefficient_generator_stack_independent_flag=True,
        weight_coefficient_generator_stack_hidden_dim=5,
    )
    if grouped:
        overrides.update(
            grouping_scope=AdaptiveParameterGroupingScopeOptions.ROWS,
            chunk_size=3,
            grouping_method=MeanGroupingConfig,
        )
        if family in ("bert", "gpt", "vit") and package_name.endswith(
            "/linear_adaptive"
        ):
            overrides.update(
                grouping_scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
                grouping_sequence_length=5 if family == "vit" else 4,
                grouping_input_order=AdaptiveParameterInputOrderOptions.BATCH_FIRST,
                attn_grouping_input_order=AdaptiveParameterInputOrderOptions.SEQUENCE_FIRST,
            )
        elif family in ("bert", "gpt", "vit"):
            overrides.update(
                attn_grouping_scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
                attn_grouping_sequence_length=5 if family == "vit" else 4,
                attn_grouping_input_order=AdaptiveParameterInputOrderOptions.SEQUENCE_FIRST,
            )
            if family == "vit":
                overrides.update(
                    ff_grouping_scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
                    ff_grouping_sequence_length=5,
                    ff_grouping_input_order=AdaptiveParameterInputOrderOptions.BATCH_FIRST,
                )
        elif family == "mlp_mixer":
            for name in ("grouping_scope", "chunk_size", "grouping_method"):
                overrides["channel_mixer_" + name] = overrides.pop(name)
            if package_name.endswith("/linear_adaptive"):
                overrides.update(
                    channel_mixer_grouping_scope=AdaptiveParameterGroupingScopeOptions.SEQUENCE,
                    channel_mixer_grouping_sequence_length=4,
                    channel_mixer_grouping_input_order=AdaptiveParameterInputOrderOptions.BATCH_FIRST,
                )
    package = model_package(package_name)
    if grouped and family == "gpt":
        with pytest.raises(ValueError, match="causal"):
            model = package.build_model(
                package.build_configuration(config_overrides=overrides)
            )
            model(inputs)
        return
    model = package.build_model(package.build_configuration(config_overrides=overrides))
    outputs = model(inputs)
    tensors = outputs if isinstance(outputs, tuple) else (outputs,)
    assert all(torch.isfinite(output).all() for output in tensors)
    loss = sum(output.square().mean() for output in tensors if output.requires_grad)
    loss.backward()
    adaptive_layers = [
        module
        for module in model.modules()
        if isinstance(module, AdaptiveLinearLayerConfig().registry_owner())
    ]
    assert adaptive_layers
    assert any(
        parameter.grad is not None
        for layer in adaptive_layers
        for parameter in layer.parameters()
    )
