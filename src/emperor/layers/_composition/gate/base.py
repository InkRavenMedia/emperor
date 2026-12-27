from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from emperor.config import ConfigBase

    from .config import GatePlacementOptions

from torch import Tensor, nn

from emperor.layers._composition.gate.validation import LayerGateValidator
from emperor.layers._options import ActivationOptions, LayerGateOptions
from emperor.layers._state import LayerState
from emperor.nn import Module


class GateCompositionAbstract(Module, ABC):
    VALIDATOR = LayerGateValidator
    model: nn.Module
    option: LayerGateOptions
    input_dim: int
    output_dim: int
    projection_dim: int
    uses_source = False
    shared = False
    placement: GatePlacementOptions | None = None

    @abstractmethod
    def effective_values(self, gate_output: Tensor) -> Tensor: ...

    @staticmethod
    def _activate(gate_output: Tensor, activation: ActivationOptions | None) -> Tensor:
        if activation is None or activation is ActivationOptions.DISABLED:
            return gate_output
        return activation(gate_output)

    def _combine(self, current: Tensor, gate: Tensor) -> Tensor:
        if self.option is LayerGateOptions.MULTIPLIER:
            return gate * current
        self.VALIDATOR.validate_addition_option(self.option)
        return current + gate

    def _project(self, current: Tensor, source: Tensor) -> Tensor:
        self.VALIDATOR.validate_operands(
            current, source, self.input_dim, self.output_dim
        )
        output = self._run_gate_model(source, self.projection_dim)
        self.VALIDATOR.validate_projection_result(output, current, self.projection_dim)
        return output

    def _zero_final_projection(self) -> None:
        from emperor.layers._stack import LayerStack

        projection = (
            self.model[-1].model if isinstance(self.model, LayerStack) else self.model
        )
        for parameter in projection.parameters(recurse=False):
            nn.init.zeros_(parameter)

    def _build_gate_model(
        self, config: ConfigBase, input_dim: int | None, output_dim: int | None
    ) -> nn.Module:
        resolved = deepcopy(config)
        for key, width in (("input_dim", input_dim), ("output_dim", output_dim)):
            if width is not None and key in resolved.__dataclass_fields__:
                setattr(resolved, key, width)
        model = resolved.build()
        self.VALIDATOR.validate_built_model(model)
        self._state_input = getattr(model, "requires_state_input", False) is True
        layer = getattr(resolved, "layer_config", resolved)
        leaf = getattr(layer, "layer_model_config", layer)
        self._row_input = getattr(leaf, "requires_row_input", False) is True
        return model

    def _run_gate_model(self, source: Tensor, width: int) -> Tensor:
        self.VALIDATOR.validate_gate_model(self.model)
        flatten = self._row_input and source.ndim > 2
        inputs = source.reshape(-1, source.shape[-1]) if flatten else source
        if self._state_input:
            output = self.model(LayerState(hidden=inputs))
            self.VALIDATOR.validate_no_gate_loss(LayerState.raw_module_loss(self.model))
        else:
            state = LayerState.run_tensor_module(self.model, inputs)
            self.VALIDATOR.validate_no_gate_loss(state.loss)
            output = state.hidden
        if isinstance(output, LayerState):
            self.VALIDATOR.validate_no_gate_loss(output.loss)
            output = output.hidden
        if flatten:
            self.VALIDATOR.validate_projection_result(output, inputs, width)
            output = output.reshape(*source.shape[:-1], width)
        return cast(Tensor, output)
