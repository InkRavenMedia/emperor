"""Public recurrent role selection and the package boundaries that consume it."""


import pytest

from emperor.layers import (
    ActivationOptions,
    HierarchicalReasoningModelRecurrentConfig,
    LastLayerBiasOptions,
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.linears import LinearLayerConfig
from models.catalog import model_package

HRM = HierarchicalReasoningModelRecurrentConfig
TRM = TinyRecursiveModelRecurrentConfig
HRM_OPTIONS = dict(recurrent_flag=True, recurrent_composition_option=HRM)


def pointwise():
    return LayerConfig(
        activation=ActivationOptions.TANH,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
        layer_model_config=LinearLayerConfig(bias_flag=True),
    )


def stack():
    return LayerStackConfig(
        num_layers=2,
        hidden_dim=7,
        apply_output_postprocessing_flag=False,
        last_layer_bias_option=LastLayerBiasOptions.ENABLED,
        layer_config=pointwise(),
    )


@pytest.mark.parametrize("prefix", ["main_model.", "main_model.step."])
def test_linears_checkpoint_recovers_only_unambiguous_role_depth(prefix):
    package = model_package("linears/linear")
    shapes = {
        f"{prefix}{role}_model.layers.{i}.model.weight_params": (8, 8)
        for role in ("low", "high")
        for i in range(3)
    }
    assert package.checkpoint_config_overrides(shapes) == {
        "hidden_dim": 8,
        "stack_num_layers": 3,
    }
    del shapes[prefix + "low_model.layers.2.model.weight_params"]
    assert "stack_num_layers" not in package.checkpoint_config_overrides(shapes)
