from dataclasses import dataclass, replace
from types import ModuleType

import pytest
import torch

from emperor.config import ConfigBase
from emperor.layers import (
    ActivationOptions,
    HierarchicalReasoningModelRecurrentConfig,
    LayerConfig,
    LayerNormPositionOptions,
    NormalizationOptions,
)
from emperor.linears import LinearLayerConfig
from model_runtime.packages import (
    ConfigValueError,
    parse_config_value,
    serialize_config_value,
)


@dataclass
class _Projection(ConfigBase):
    dtype: object = None
    structure: object = None
    optional: float | None = 1.0


def test_nested_role_json_is_lossless():
    from model_runtime.packages import register_config_object_type

    register_config_object_type(_Projection)
    register_config_object_type(_Projection)
    module = ModuleType("test_config")
    module.__annotations__ = {"ROLE": ConfigBase | None}
    module.ActivationOptions = ActivationOptions
    role = _Projection(
        dtype=torch.float32,
        structure={
            "layers": [(_Projection(dtype=torch.bfloat16), False, 0, None)],
            "activation": ActivationOptions.TANH,
            "literal": "ActivationOptions.TANH",
        },
        optional=None,
    )
    encoded = serialize_config_value(role)
    assert isinstance(encoded, str)
    assert parse_config_value(module, "ROLE", encoded) == role
    for raw in (
        '{"type":"os.system"}',
        '{"type":"_Projection","dtype":{"$dtype":"load"}}',
    ):
        with pytest.raises(ConfigValueError):
            parse_config_value(module, "ROLE", raw)
    with pytest.raises(TypeError):
        register_config_object_type(str)


def test_unsupported_object_does_not_degrade_to_repr():
    with pytest.raises(ConfigValueError, match="_Projection"):
        serialize_config_value(_Projection(dtype=object()))


def _config():
    low = LayerConfig(
        layer_model_config=LinearLayerConfig(bias_flag=True),
        activation=ActivationOptions.TANH,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
    )
    return HierarchicalReasoningModelRecurrentConfig(
        input_dim=4,
        output_dim=4,
        low_block_config=low,
        high_block_config=replace(low, activation=ActivationOptions.RELU),
        low_cycles=2,
        high_cycles=3,
        initial_iterations=2,
        iteration_increment=1,
        forward_calls_before_iteration_increment=4,
        smooth_iteration_growth_flag=True,
        no_gradient_transition_count=0,
        initialization_standard_deviation=1.0,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
    )
