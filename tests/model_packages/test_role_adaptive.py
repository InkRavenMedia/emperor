from importlib import import_module

import pytest
import torch

from emperor.augmentations.adaptive_parameters import (
    AdditiveDynamicBiasConfig,
    GeneratorDynamicBiasConfig,
    LinearDecayConfig,
    LowRankDynamicWeightConfig,
    MaskDimensionOptions,
    MatrixBiasMixtureConfig,
    MatrixWeightsMixtureConfig,
    MultiplicativeDynamicBiasConfig,
    OuterProductDynamicWeightConfig,
    PerAxisScoreMaskConfig,
    StandardDynamicDiagonalConfig,
    TopSliceAxisMaskConfig,
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerNormPositionOptions,
)
from emperor.linears import LinearLayerConfig
from model_runtime.inspection import configuration_schema
from models._projection_model import ProjectionModelOptions
from models.vit._role_adaptive import adaptive_projection, pop_role_adaptive
from tests.model_packages.test_soft_moe_cli import cli_values
from tests.model_packages.test_vit_residual_query import VIT_PACKAGES, build_encoder

ROLES = (
    "residual_query_",
    "cluster_residual_query_",
    "recurrent_halting_",
    "cluster_halting_",
)


@pytest.mark.parametrize("package", VIT_PACKAGES, ids=lambda p: p.catalog_key)
def test_vit_role_controls_are_selectable_and_round_trip(package):
    schema = {f.key: f for f in configuration_schema(package).fields}
    spec = package.runtime_defaults_spec
    for role in ROLES:
        key = role.upper() + "WEIGHT_OPTION"
        assert {
            "MatrixWeightsMixtureConfig",
            "LowRankDynamicWeightConfig",
            "OuterProductDynamicWeightConfig",
        } <= set(schema[key].choices)
        assert any(
            rule.key == role.upper() + "MODEL_OPTION"
            and rule.values == ("ADAPTIVE_LINEAR",)
            for rule in schema[key].applicable_when
        )
        values = cli_values(
            package,
            [
                schema[key].flag,
                "LowRankDynamicWeightConfig",
                schema[role.upper() + "GENERATOR_DEPTH"].flag,
                "2",
                schema[role.upper() + "WEIGHT_GENERATOR_STACK_NUM_LAYERS"].flag,
                "4",
            ],
        )
        assert spec.parse_overrides(spec.serialize_overrides(values)) == values
        assert values[role + "weight_option"] is LowRankDynamicWeightConfig


@pytest.mark.parametrize("prefix", ROLES)
def test_role_generators_bind_independently_to_the_bank_and_bias(prefix):
    source = import_module("models.vit.expert_linear_adaptive.config")
    values = {
        prefix + "weight_option": MatrixWeightsMixtureConfig,
        prefix + "adaptive_generator_stack_num_layers": 5,
        prefix + "adaptive_generator_stack_hidden_dim": 32,
        prefix
        + "adaptive_generator_stack_layer_norm_position": LayerNormPositionOptions.BEFORE,
        prefix + "adaptive_generator_stack_weighted_residual_flag": True,
        prefix
        + "adaptive_generator_stack_last_layer_bias_option": LastLayerBiasOptions.DISABLED,
        prefix + "weight_mixture_num_experts": 12,
        prefix + "bias_option_flag": True,
        prefix + "bias_option": GeneratorDynamicBiasConfig,
    }
    remaining = {**values, "hidden_dim": 3, prefix + "model_option": None}
    assert pop_role_adaptive(prefix, remaining, source) == values
    assert remaining == {"hidden_dim": 3, prefix + "model_option": None}
    for changes, bank, weight_size, bias_size in (
        ({}, 12, (5, 32), (5, 32)),
        ({"adaptive_generator_stack_num_layers": 4}, 12, (4, 32), (4, 32)),
        ({"weight_mixture_num_experts": 24}, 24, (5, 32), (5, 32)),
        (
            {
                "weight_generator_stack_hidden_dim": 13,
                "bias_generator_stack_num_layers": 3,
            },
            12,
            (5, 13),
            (3, 32),
        ),
    ):
        scoped = values | {prefix + k: v for k, v in changes.items()}
        projection = adaptive_projection(prefix, scoped, source, bias_flag=True)
        config = projection.adaptive_augmentation_config
        assert (
            config.model_config.num_layers
            == scoped[prefix + "adaptive_generator_stack_num_layers"]
        )
        for component, size in (("weight", weight_size), ("bias", bias_size)):
            generator = getattr(config, component + "_config").model_config
            if any(k.startswith(component + "_generator_stack_") for k in changes):
                assert (generator.num_layers, generator.hidden_dim) == size
            else:
                assert generator is None
        layer = projection.build(type(projection)(input_dim=32, output_dim=32))
        adaptive = layer.adaptive_behaviour
        assert adaptive.weight_model.parameter_bank.shape == (bank, 32, 32)
        assert (
            len(adaptive.weight_model.model),
            adaptive.weight_model.model.cfg.hidden_dim,
        ) == weight_size
        assert (
            len(adaptive.bias_model.model),
            adaptive.bias_model.model.cfg.hidden_dim,
        ) == bias_size
        assert adaptive.weight_model.model[-1].model.bias_params is None
        assert layer.bias_params is not None
        output = layer.forward_hidden(torch.randn(2, 32))
        assert output.shape == (2, 32) and output.isfinite().all()


def test_bias_bank_can_use_a_separate_generator_with_adaptive_weights_disabled():
    prefix = "cluster_residual_query_"
    source = import_module("models.vit.linear.config")
    values = {
        "weight_option_flag": False,
        "weight_share_generator_flag": False,
        "weight_normalization_learnable_scale_flag": False,
        "bias_option_flag": True,
        "bias_option": MatrixBiasMixtureConfig,
        "bias_mixture_num_experts": 7,
        "bias_generator_stack_hidden_dim": 13,
        "bias_generator_stack_num_layers": 4,
        "diagonal_option_flag": False,
        "mask_option_flag": False,
    }
    projection = adaptive_projection(
        prefix, {prefix + k: v for k, v in values.items()}, source, bias_flag=True
    )
    layer = projection.build(type(projection)(input_dim=8, output_dim=8))
    adaptive = layer.adaptive_behaviour
    assert adaptive.weight_model is None
    assert adaptive.bias_model.parameter_bank.shape == (7, 8)
    assert len(adaptive.bias_model.model) == 4
    assert adaptive.bias_model.model.cfg.hidden_dim == 13
    assert layer.forward_hidden(torch.randn(2, 8)).shape == (2, 8)


def test_explicit_disabled_query_flags_keep_a_plain_projection():
    package = next(p for p in VIT_PACKAGES if p.catalog_key == "vit/linear")
    config = build_encoder(
        package,
        residual_query_model_option=ProjectionModelOptions.LINEAR,
        residual_query_adaptive_generator_stack_weighted_residual_flag=False,
        residual_query_bias_option_flag=False,
        residual_query_weight_option_flag=False,
    )
    assert type(config.residual_config.model_config) is LinearLayerConfig


@pytest.mark.parametrize("prefix", ROLES)
def test_diagonal_and_mask_controls_apply_to_their_own_generators(prefix):
    source = import_module("models.vit.linear.config")
    values = {
        "weight_option_flag": False,
        "diagonal_option_flag": True,
        "diagonal_option": StandardDynamicDiagonalConfig,
        "diagonal_output_activation": ActivationOptions.TANH,
        "mask_option_flag": True,
        "row_mask_option": TopSliceAxisMaskConfig,
        "mask_dimension_option": MaskDimensionOptions.ROW,
        "mask_transition_width": 0.3,
    }
    projection = adaptive_projection(
        prefix, {prefix + k: v for k, v in values.items()}, source, bias_flag=False
    )
    layer = projection.build(type(projection)(input_dim=8, output_dim=8))
    assert layer.diagonal_config.output_activation is ActivationOptions.TANH
    assert layer.mask_config.mask_dimension_option is MaskDimensionOptions.ROW
    assert layer.mask_config.mask_transition_width == 0.3
    assert layer.forward_hidden(torch.randn(2, 8)).shape == (2, 8)


@pytest.mark.parametrize(
    "family", [LowRankDynamicWeightConfig, OuterProductDynamicWeightConfig]
)
def test_other_weight_families_require_their_own_options(family):
    source = import_module("models.vit.linear.config")
    prefix = "cluster_residual_query_"
    settings = {
        prefix + "weight_option": family,
        prefix + "generator_depth": 2,
        prefix + "weight_generator_stack_num_layers": 4,
        prefix + "weight_generator_stack_hidden_dim": 13,
        prefix + "weight_share_generator_flag": False,
    }
    projection = adaptive_projection(prefix, settings, source, bias_flag=False)
    assert type(projection.adaptive_augmentation_config.weight_config) is family
    layer = projection.build(type(projection)(input_dim=8, output_dim=8))
    weight = layer.adaptive_behaviour.weight_model
    for generator in (weight.input_model, weight.output_model):
        assert generator.generator_depth == 2
        assert len(generator.model) == 4
        assert generator.model.cfg.hidden_dim == 13
    assert layer.forward_hidden(torch.randn(2, 8)).shape == (2, 8)
    with pytest.raises(ValueError, match="weight_mixture_num_experts"):
        adaptive_projection(
            prefix,
            settings | {prefix + "weight_mixture_num_experts": 12},
            source,
            bias_flag=False,
        )


@pytest.mark.parametrize(
    "invalid, message",
    [
        ({"bias_mixture_num_experts": 12}, "bias_option_flag"),
        ({"bias_option": GeneratorDynamicBiasConfig}, "bias_option_flag"),
        (
            {"bias_option_flag": True, "bias_option": MatrixBiasMixtureConfig},
            "bias_flag",
        ),
        ({"generator_depth": 4}, "generator_depth"),
        ({"weight_share_generator_flag": True}, "weight_share_generator_flag"),
        (
            {"weight_normalization_option": WeightNormalizationOptions.RMS},
            "weight_normalization_option",
        ),
        (
            {
                "weight_option": OuterProductDynamicWeightConfig,
                "weight_normalization_position_option": WeightNormalizationPositionOptions.AFTER_OUTER_PRODUCT,
            },
            "weight_normalization_option",
        ),
        ({"weight_mixture_num_experts": 0}, "weight_mixture_num_experts"),
        ({"weight_generator_stack_num_layers": 0}, "num_layers"),
        ({"adaptive_generator_stack_hidden_dim": 0}, "hidden_dim"),
        ({"adaptive_generator_stack_num_layers": -1}, "num_layers"),
        (
            {
                "bias_option_flag": True,
                "bias_option": GeneratorDynamicBiasConfig,
                "bias_generator_stack_hidden_dim": -1,
            },
            "hidden_dim",
        ),
        (
            {"diagonal_output_activation": ActivationOptions.TANH},
            "diagonal_option_flag",
        ),
        ({"mask_threshold": 0.3}, "mask_option_flag"),
        (
            {
                "mask_option_flag": True,
                "row_mask_option": PerAxisScoreMaskConfig,
                "mask_transition_width": 0.3,
            },
            "mask_transition_width",
        ),
        (
            {"weight_option_flag": False, "weight_mixture_num_experts": 12},
            "weight_option_flag",
        ),
    ],
)
def test_reject_inapplicable_role_options(invalid, message):
    source = import_module("models.vit.linear.config")
    prefix = "recurrent_halting_"
    with pytest.raises(ValueError, match=message):
        adaptive_projection(
            prefix, {prefix + k: v for k, v in invalid.items()}, source, bias_flag=False
        )


@pytest.mark.parametrize(
    "bias_option",
    [GeneratorDynamicBiasConfig, MultiplicativeDynamicBiasConfig],
)
def test_bias_decay_requires_a_family_that_applies_decay(bias_option):
    source = import_module("models.vit.linear.config")
    prefix = "cluster_residual_query_"
    values = {
        prefix + "bias_option_flag": True,
        prefix + "bias_option": bias_option,
        prefix + "bias_decay_option": LinearDecayConfig,
        prefix + "bias_decay_rate": 0.1,
    }
    with pytest.raises(ValueError, match="bias_decay_option"):
        adaptive_projection(prefix, values, source, bias_flag=True)
    values[prefix + "bias_option"] = AdditiveDynamicBiasConfig
    result = adaptive_projection(prefix, values, source, bias_flag=True)
    assert (
        result.adaptive_augmentation_config.bias_config.decay_config
        == LinearDecayConfig(0.1, 0)
    )


@pytest.mark.parametrize("role", ["weight", "bias"])
def test_component_width_requires_a_hidden_layer(role):
    source = import_module("models.vit.linear.config")
    prefix = "recurrent_halting_"
    values = {
        prefix + "bias_option_flag": True,
        prefix + "bias_option": GeneratorDynamicBiasConfig,
        prefix + "adaptive_generator_stack_num_layers": 1,
        prefix + role + "_generator_stack_hidden_dim": 13,
    }
    with pytest.raises(ValueError, match=role + "_generator_stack_hidden_dim"):
        adaptive_projection(prefix, values, source, bias_flag=True)
    values[prefix + role + "_generator_stack_num_layers"] = 2
    result = adaptive_projection(prefix, values, source, bias_flag=True)
    assert (
        getattr(
            result.adaptive_augmentation_config, role + "_config"
        ).model_config.hidden_dim
        == 13
    )


def test_structured_bias_settings_cannot_shadow_component_overrides():
    source = import_module("models.vit.linear.config")
    prefix = "cluster_halting_"
    bias = AdditiveDynamicBiasConfig(
        gate_activation=ActivationOptions.TANH, decay_config=LinearDecayConfig(0.1, 0)
    )
    values = {
        prefix + "weight_option": MatrixWeightsMixtureConfig,
        prefix + "bias_option_flag": True,
        prefix + "bias_option": bias,
    }
    result = adaptive_projection(prefix, values, source, bias_flag=True)
    assert result.adaptive_augmentation_config.bias_config == bias
    with pytest.raises(ValueError, match="bias_decay_option"):
        adaptive_projection(
            prefix,
            values | {prefix + "bias_decay_option": LinearDecayConfig},
            source,
            bias_flag=True,
        )
    bias.model_config = result.adaptive_augmentation_config.model_config
    with pytest.raises(ValueError, match="bias_generator_stack_num_layers"):
        adaptive_projection(
            prefix,
            values | {prefix + "bias_generator_stack_num_layers": 4},
            source,
            bias_flag=True,
        )


@pytest.mark.parametrize("package", VIT_PACKAGES, ids=lambda p: p.catalog_key)
def test_inner_query_accepts_a_structured_template(package):
    values = cli_values(
        package,
        [
            "--residual-query-model-config",
            '{"type":"LinearLayerConfig","bias_flag":false}',
        ],
    )
    spec = package.runtime_defaults_spec
    replay = spec.parse_overrides(spec.serialize_overrides(values))
    model = build_encoder(package, **replay).build()
    query = model.pipeline.residual.connection.query_model
    assert isinstance(query.cfg, LinearLayerConfig)
    assert query.bias_params is None
    with pytest.raises(ValueError, match="residual_query_model_config"):
        build_encoder(
            package, **values, residual_query_model_option=ProjectionModelOptions.LINEAR
        )
