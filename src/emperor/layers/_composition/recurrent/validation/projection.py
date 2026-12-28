from __future__ import annotations

from dataclasses import fields
from typing import TYPE_CHECKING

from torch import Tensor

from emperor.config import ConfigBase
from emperor.layers._composition.recurrent.config import RecurrentCompositionConfig
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from torch import nn


class RecurrentProjectionValidator:
    @staticmethod
    def validate_template(template: object, input_dim: int, output_dim: int) -> None:
        if not isinstance(template, ConfigBase) or isinstance(
            template, RecurrentCompositionConfig
        ):
            raise TypeError(
                "A projection requires a non-recurrent ConfigBase template."
            )
        if not {"input_dim", "output_dim"}.issubset(
            {field.name for field in fields(template)}
        ):
            raise TypeError(
                "Projection models must declare input_dim and output_dim fields."
            )
        for value in (input_dim, output_dim):
            if type(value) is not int or value < 1:
                raise ValueError("Projection dimensions must be positive integers.")

    @staticmethod
    def validate_model(model: nn.Module) -> None:
        if getattr(model, "requires_sequence_input", False):
            raise ValueError(
                "Projection models must process independent rows without sequence context."
            )

    @staticmethod
    def validate_input(hidden: Tensor, width: int) -> None:
        if hidden.ndim < 1 or hidden.size(-1) != width:
            raise ValueError(f"Projection input must end in {width} features.")

    @staticmethod
    def validate_output(output: object, rows: Tensor, width: int) -> None:
        if not isinstance(output, LayerState) or not isinstance(
            getattr(output, "hidden", None), Tensor
        ):
            raise TypeError(
                "Use a LinearLayerConfig or a block returning LayerState for a projection."
            )
        if (
            output.hidden.shape != (rows.size(0), width)
            or output.hidden.device != rows.device
        ):
            raise ValueError(
                f"Projection must preserve rows and device and return {width} features."
            )
        if output.loss is not None:
            raise ValueError(
                "Choose a projection without auxiliary losses. Only transition models propagate losses."
            )
