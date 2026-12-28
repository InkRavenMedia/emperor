from copy import deepcopy
from dataclasses import fields, replace

import pytest
import torch

from emperor.layers import (
    ActivationOptions,
    GlobalWorkspaceRecurrentConfig,
    LayerNormPositionOptions,
    NormalizationOptions,
)
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.linears import LinearLayerConfig
from models._recurrent_projection import (
    RecurrentProjectionModelConfig,
    RecurrentProjectionModelOptions,
)
from support.layers import linear_stack_config


def test_dimension_overrides_inherit_the_selected_projection_stack():
    choice = RecurrentProjectionModelOptions.ADAPTIVE_LINEAR_STACK
    template = RecurrentProjectionModelConfig(
        model_option=choice,
        stack_hidden_dim=9,
        stack_num_layers=2,
        generator_num_layers=2,
        generator_hidden_dim=5,
    )
    override = RecurrentProjectionModelConfig(input_dim=4, output_dim=3)
    model = template.build(override)
    assert len(model.layers) == 2 and model.layers[0].output_dim == 9
    assert model.layers[0].model.adaptive_behaviour.bias_model is not None
    assert template.model_option is choice and template.input_dim is None
    assert override.model_option is None
    assert all(
        f.default is None and f.metadata["help"].strip() for f in fields(template)
    )
    default = RecurrentProjectionModelConfig().build(override)
    assert default.weight_params.shape == (4, 3)


def test_projection_defaults_require_bound_widths_and_a_valid_selection():
    template = RecurrentProjectionModelConfig(input_dim=4)
    with pytest.raises(ValueError, match="dimensions"):
        template.build()
    with pytest.raises(TypeError, match="model_option"):
        template.build(RecurrentProjectionModelConfig(output_dim=3, model_option=False))
    with pytest.raises(ValueError, match="stack option"):
        template.build(
            RecurrentProjectionModelConfig(
                output_dim=3, activation=ActivationOptions.TANH
            )
        )
    assert template.output_dim is None and template.model_option is None


def test_implicit_linear_projection_and_explicit_default_share_checkpoint_identity():
    role = RecurrentProjectionModelConfig()
    template = GlobalWorkspaceRecurrentConfig(
        input_dim=4,
        output_dim=4,
        initial_iterations=1,
        max_steps=1,
        iteration_increment=1,
        forward_calls_before_iteration_increment=1,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
        block_config=linear_stack_config(4, bias_flag=True),
        write_config=role,
    )
    explicit = replace(
        template,
        write_config=replace(role, model_option=RecurrentProjectionModelOptions.LINEAR),
    )
    implicit_state = template.build().state_dict()
    explicit_state = explicit.build().state_dict()
    assert (
        implicit_state._metadata[""]["emperor_recurrent_v1"]
        == (explicit_state._metadata[""]["emperor_recurrent_v1"])
    )
    assert role.model_option is None


def test_role_binds_a_tensor_model_per_projection_without_changing_the_template():
    template = LinearLayerConfig(input_dim=1, output_dim=2, bias_flag=False)
    left = RecurrentProjection(template, 3, 5)
    right = RecurrentProjection(template, 3, 5)
    assert left.model.weight_params is not right.model.weight_params
    assert left.model.bias_params is None and (
        template.input_dim,
        template.output_dim,
    ) == (1, 2)
    values = torch.randn(4, 7, 3)
    with torch.no_grad():
        left.model.weight_params.fill_(2)
    torch.testing.assert_close(
        left(values), 2 * values.sum(-1, keepdim=True).expand(4, 7, 5)
    )


@pytest.mark.parametrize("option", list(RecurrentProjectionModelOptions))
def test_four_role_presets_retain_width_depth_and_adaptive_generators(option):
    stacked = option.name.endswith("STACK")
    adaptive = option.name.startswith("ADAPTIVE")
    config = RecurrentProjectionModelConfig(
        model_option=option,
        stack_num_layers=3 if stacked else None,
        stack_hidden_dim=11 if stacked else None,
        generator_num_layers=2 if adaptive else None,
        generator_hidden_dim=9 if adaptive else None,
        activation=ActivationOptions.TANH if stacked else None,
        layer_norm_position=LayerNormPositionOptions.DISABLED if stacked else None,
        normalization=NormalizationOptions.RMS_NORM if stacked else None,
    )
    original = deepcopy(config)
    projection = RecurrentProjection(config, 32, 4)
    values = torch.randn(2, 5, 32, requires_grad=True)
    outputs = projection(values)
    assert outputs.shape == (2, 5, 4)
    outputs.sum().backward()
    assert config == original and values.grad.abs().sum() > 0
    selected = projection.model
    if stacked:
        assert len(selected.layers) == 3 and selected.layers[0].output_dim == 11
        assert selected.layers[0].cfg.activation is ActivationOptions.TANH
        selected = selected.layers[0].model
    if adaptive:
        generator = selected.adaptive_behaviour.bias_model.model
        assert len(generator.layers) == 2 and generator.layers[0].output_dim == 9
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in generator.parameters()
        )
    else:
        assert selected.weight_params.grad.abs().sum() > 0


def test_explicit_stack_layer_and_rejected_controls():
    template = linear_stack_config(4, bias_flag=True)
    assert RecurrentProjection(template, 4, 1)(torch.rand(8, 4)).shape == (8, 1)
    invalid = RecurrentProjectionModelConfig(
        model_option=RecurrentProjectionModelOptions.LINEAR, generator_hidden_dim=3
    )
    with pytest.raises(ValueError, match="adaptive"):
        RecurrentProjection(invalid, 4, 1)
    with pytest.raises(
        (TypeError, ValueError), match="hidden_dim must be greater than 0"
    ):
        RecurrentProjection(replace(template, hidden_dim=0, num_layers=3), 4, 1)


def test_config_parser_accepts_the_four_role_names_and_canonical_enum_tokens():
    from model_runtime.packages.configuration import (
        parse_config_value,
        serialize_config_value,
    )
    from models.linears.linear import config as module

    for choice in RecurrentProjectionModelOptions:
        raw = (
            '{"type":"GlobalWorkspaceRecurrentConfig","write_config":{"type":"RecurrentProjectionModelConfig","model_option":"'
            + choice.name
            + '"}}'
        )
        template = parse_config_value(module, "RECURRENT_VARIANT_CONFIG", raw)
        assert template.write_config.model_option is choice
        canonical = serialize_config_value(template)
        assert (
            parse_config_value(module, "RECURRENT_VARIANT_CONFIG", canonical)
            == template
        )
    with pytest.raises(ValueError, match="model_option"):
        parse_config_value(
            module, "RECURRENT_VARIANT_CONFIG", raw.replace(choice.name, "TYPO")
        )
