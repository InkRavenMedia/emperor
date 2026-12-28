from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING

from emperor.layers._composition.recurrent.validation.projection import (
    RecurrentProjectionValidator,
)
from emperor.layers._state import LayerState
from emperor.linears import LinearAbstract, LinearLayerConfig
from emperor.nn import Module

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.config import ConfigBase


class RecurrentProjection(Module):
    """An independently bound pointwise role, shared across all reasoning steps."""

    VALIDATOR = RecurrentProjectionValidator

    def __init__(
        self, config: ConfigBase | None, input_dim: int, output_dim: int
    ) -> None:
        super().__init__()
        template = (
            LinearLayerConfig(bias_flag=True) if config is None else deepcopy(config)
        )
        self.VALIDATOR.validate_template(template, input_dim, output_dim)
        self.input_dim = input_dim
        self.output_dim = output_dim
        bound = replace(template, input_dim=input_dim, output_dim=output_dim)
        self.model = bound.build()
        self.VALIDATOR.validate_model(self.model)

    def forward(self, hidden: Tensor) -> Tensor:
        self.VALIDATOR.validate_input(hidden, self.input_dim)
        rows = hidden.reshape(-1, self.input_dim)
        if isinstance(self.model, LinearAbstract):
            output = LayerState.run_tensor_module(self.model, rows)
        else:
            output = self.model(LayerState(hidden=rows))
        self.VALIDATOR.validate_output(output, rows, self.output_dim)
        return output.hidden.reshape(*hidden.shape[:-1], self.output_dim)
