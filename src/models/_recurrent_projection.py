from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

from emperor.config import ConfigBase, optional_field
from emperor.layers import (
    ActivationOptions,
    LayerNormPositionOptions,
    LayerStackConfig,
    NormalizationOptions,
)
from models._sequence_expansion_controls import (
    SequenceExpansionFlatOptions,
    resolve_sequence_expansion_model,
)
from models._sequence_expansion_controls import (
    SequenceExpansionModelOptions as RecurrentProjectionModelOptions,
)

if TYPE_CHECKING:
    from emperor.nn import Module


@dataclass
class RecurrentProjectionModelConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature width bound by the role.")
    output_dim: int | None = optional_field("Output feature width bound by the role.")
    model_option: RecurrentProjectionModelOptions | None = optional_field(
        "Projection family. Omit for a single linear layer."
    )
    bias_flag: bool | None = optional_field("Enable the projection bias.")
    stack_num_layers: int | None = optional_field("Number of layers in a stack.")
    stack_hidden_dim: int | None = optional_field("Hidden width of a stack.")
    generator_num_layers: int | None = optional_field(
        "Number of layers in the adaptive bias generator."
    )
    generator_hidden_dim: int | None = optional_field(
        "Hidden width of the adaptive bias generator."
    )
    activation: ActivationOptions | None = optional_field(
        "Activation of the projection stack."
    )
    layer_norm_position: LayerNormPositionOptions | None = optional_field(
        "Normalization position inside each stack layer."
    )
    normalization: NormalizationOptions | None = optional_field(
        "Normalization used by the projection stack."
    )

    def __post_init__(self) -> None:
        for key, enum_type in (
            ("model_option", RecurrentProjectionModelOptions),
            ("activation", ActivationOptions),
            ("layer_norm_position", LayerNormPositionOptions),
            ("normalization", NormalizationOptions),
        ):
            value = getattr(self, key)
            if type(value) is str:
                try:
                    setattr(self, key, enum_type[value])
                except KeyError as error:
                    names = ", ".join(enum_type.__members__)
                    raise ValueError(f"{key} must select one of {names}.") from error
        super().__post_init__()

    def with_recurrent_defaults(self) -> Self:
        if self.model_option is not None:
            return self
        return replace(self, model_option=RecurrentProjectionModelOptions.LINEAR)

    def resolve(self, width: int) -> ConfigBase:
        option = self.with_recurrent_defaults().model_option
        if type(option) is not RecurrentProjectionModelOptions:
            raise TypeError("model_option must select a recurrent projection model.")
        controls = SequenceExpansionFlatOptions(
            sequence_expansion_model_option=option,
            sequence_expansion_model_bias_flag=self.bias_flag,
            sequence_expansion_model_stack_num_layers=self.stack_num_layers,
            sequence_expansion_model_stack_hidden_dim=self.stack_hidden_dim,
            sequence_expansion_model_adaptive_bias_generator_num_layers=self.generator_num_layers,
            sequence_expansion_model_adaptive_bias_generator_hidden_dim=self.generator_hidden_dim,
        )
        template = resolve_sequence_expansion_model(None, controls, width)
        if template is None:
            raise ValueError("A projection requires an explicit model option.")
        changes = {
            name: getattr(self, name)
            for name in ("activation", "layer_norm_position", "normalization")
            if getattr(self, name) is not None
        }
        if changes:
            if not isinstance(template, LayerStackConfig):
                raise ValueError(
                    "Projection activation or normalization requires a stack option."
                )
            assert template.layer_config is not None
            template.layer_config = replace(template.layer_config, **changes)
        return template

    def build(self, overrides: ConfigBase | None = None) -> Module:
        bound = deepcopy(self)
        if overrides is not None:
            bound.update(overrides)
        if bound.input_dim is None or bound.output_dim is None:
            raise ValueError("Bind the projection's input and output dimensions first.")
        template = bound.resolve(bound.input_dim)
        return replace(
            template, input_dim=bound.input_dim, output_dim=bound.output_dim
        ).build()
