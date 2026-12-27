from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import Tensor, nn

from emperor.layers._composition.gate import GateCompositionAbstract
from emperor.layers._options import ActivationOptions
from emperor.layers._pipeline.delegates.validation import (
    LayerPostprocessingDelegateValidator,
)
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.layers._composition.gate.config import GateCompositionConfig
    from emperor.layers._config import LayerConfig
    from emperor.layers._state import LayerState


class LayerPostprocessingDelegate(Module):
    VALIDATOR = LayerPostprocessingDelegateValidator

    def __init__(
        self,
        cfg: LayerConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.VALIDATOR.validate(self)
        self.activation_function = cast(ActivationOptions, self.cfg.activation)
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.gate_config = self.cfg.gate_config
        self.dropout_probability = cast(float, self.cfg.dropout_probability)

        self.gate = self.__build_gate()
        self.dropout = self.__build_dropout()

    @property
    def parallel(self) -> bool:
        return self.gate_config is not None and self.gate_config.parallel()

    def __build_gate(self) -> GateCompositionAbstract | None:
        if self.gate_config is not None and self.gate_config.parallel():
            gate = self.gate_config.build_for(self.input_dim, self.output_dim)
        else:
            gate = self._build_from_config(self.gate_config, gate_dim=self.output_dim)
        self.VALIDATOR.validate_built_gate_type(gate)
        return cast("GateCompositionAbstract | None", gate)

    def __build_dropout(self) -> nn.Dropout | None:
        dropout_is_enabled = self.dropout_probability > 0.0
        if dropout_is_enabled:
            return nn.Dropout(self.dropout_probability)
        return None

    def bind_shared_gate(
        self, config: GateCompositionConfig, gate: GateCompositionAbstract
    ) -> None:
        self.gate_config = config
        self.gate = gate

    def process(self, state: LayerState, *, source: Tensor | None = None) -> LayerState:
        hidden = self.__maybe_apply_activation(state.hidden)
        hidden = self.__maybe_apply_gate(hidden, source)
        hidden = self.__maybe_apply_dropout(hidden)
        state.hidden = hidden
        return state

    def __maybe_apply_activation(self, hidden: Tensor) -> Tensor:
        if self.activation_function != ActivationOptions.DISABLED:
            return self.activation_function(hidden)
        return hidden

    def __maybe_apply_gate(
        self,
        hidden: Tensor,
        source: Tensor | None,
    ) -> Tensor:
        if self.gate is None:
            return hidden
        if self.parallel:
            return self.gate(hidden, source=source)
        return self.gate(hidden)

    def __maybe_apply_dropout(self, hidden: Tensor) -> Tensor:
        if self.dropout is not None:
            return self.dropout(hidden)
        return hidden
