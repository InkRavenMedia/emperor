"""Mirror a validated feed-forward stack without mutating its template."""

from copy import deepcopy
from dataclasses import fields
from typing import cast

from emperor.config import ConfigBase
from emperor.layers import (
    LayerStackConfig,
    MirroredLayerStackConfig,
    RecurrentCompositionConfig,
)


def mirror_stack_config(
    stack_config: ConfigBase,
    *,
    input_dim: int,
    output_dim: int,
) -> ConfigBase:
    from emperor.experts import MixtureOfExpertsModelConfig

    if isinstance(stack_config, LayerStackConfig):
        return _mirror_layers(stack_config, input_dim, output_dim)
    if isinstance(stack_config, MixtureOfExpertsModelConfig):
        mirrored = deepcopy(stack_config)
        mirrored.input_dim = input_dim
        mirrored.output_dim = output_dim
        mirrored.stack_config = _mirror_layers(
            cast(LayerStackConfig, mirrored.stack_config), input_dim, output_dim
        )
        return mirrored
    recurrent_config = cast(RecurrentCompositionConfig, stack_config)
    mirrored = deepcopy(recurrent_config)
    mirrored.input_dim = input_dim
    mirrored.output_dim = output_dim
    mirrored.map_transition_configs(
        lambda transition_config: mirror_stack_config(
            transition_config,
            input_dim=output_dim,
            output_dim=output_dim,
        )
    )
    return mirrored


def _mirror_layers(
    stack: LayerStackConfig, input_dim: int, output_dim: int
) -> MirroredLayerStackConfig:
    if isinstance(stack, MirroredLayerStackConfig):
        mirrored = deepcopy(stack)
        mirrored.input_dim = input_dim
        mirrored.output_dim = output_dim
        return mirrored
    values = {
        field.name: deepcopy(getattr(stack, field.name))
        for field in fields(LayerStackConfig)
    }
    values.update(input_dim=input_dim, output_dim=output_dim)
    return MirroredLayerStackConfig(**values)
