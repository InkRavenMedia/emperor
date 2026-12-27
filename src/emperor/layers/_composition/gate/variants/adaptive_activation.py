from typing import cast

from torch import Tensor

from emperor.config import ConfigBase
from emperor.layers._composition.gate.base import GateCompositionAbstract
from emperor.layers._composition.gate.config import AdaptiveActivationGateConfig
from emperor.layers._options import ActivationOptions, LayerGateOptions


class AdaptiveActivationGate(GateCompositionAbstract):
    uses_source = True
    composition_label = "ACTIVATION_BLEND"

    def __init__(
        self,
        cfg: AdaptiveActivationGateConfig,
        overrides: AdaptiveActivationGateConfig | None = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_parallel_constructor(type(self), cfg, overrides)
        self.cfg: AdaptiveActivationGateConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate_bound_config(self.cfg)
        self.placement = self.cfg.placement
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.projection_dim = self.cfg.projection_width(self.output_dim)
        self.activation = ActivationOptions.SIGMOID
        self.option = LayerGateOptions.MULTIPLIER
        self.model = self._build_gate_model(
            cast(ConfigBase, self.cfg.model_config), self.input_dim, self.projection_dim
        )
        self.first = self.cfg.first_activation or ActivationOptions.GELU
        self.second = self.cfg.second_activation or ActivationOptions.SQUARED_RELU

    def forward(self, current: Tensor, *, source: Tensor) -> Tensor:
        projection = self._project(current, source)
        gate = self.effective_values(projection)
        left = (
            current if self.first is ActivationOptions.DISABLED else self.first(current)
        )
        right = (
            current
            if self.second is ActivationOptions.DISABLED
            else self.second(current)
        )
        return (1 - gate) * left + gate * right

    def effective_values(self, gate_output: Tensor) -> Tensor:
        return self.activation(gate_output)
