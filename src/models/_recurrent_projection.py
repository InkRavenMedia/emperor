"""Model Package shorthand for layer-owned independent reasoning projections."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from emperor.config import ConfigBase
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
    """Expand one of the four existing model choices at the role's bound width."""

    input_dim: int | None = None
    output_dim: int | None = None
    model_option: RecurrentProjectionModelOptions = (
        RecurrentProjectionModelOptions.LINEAR
    )
    bias_flag: bool | None = None
    stack_num_layers: int | None = None
    stack_hidden_dim: int | None = None
    generator_num_layers: int | None = None
    generator_hidden_dim: int | None = None
    activation: ActivationOptions | None = None
    layer_norm_position: LayerNormPositionOptions | None = None
    normalization: NormalizationOptions | None = None

    def __post_init__(self) -> None:
        # Keep hand-written Workbench JSON as convenient as flat package
        # selectors. Canonical serialization still uses the typed enum value.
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

    def resolve(self, width: int) -> ConfigBase:
        if type(self.model_option) is not RecurrentProjectionModelOptions:
            raise TypeError("model_option must select a recurrent projection model.")
        controls = SequenceExpansionFlatOptions(
            sequence_expansion_model_option=self.model_option,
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
