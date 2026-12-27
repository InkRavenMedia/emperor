from typing import cast

from torch import Tensor

from emperor.config import ConfigBase
from emperor.layers._composition.gate.base import GateCompositionAbstract
from emperor.layers._composition.gate.config import MishGLUGateConfig
from emperor.layers._options import ActivationOptions, LayerGateOptions


class MishGLUGate(GateCompositionAbstract):
    uses_source = True

    def __init__(
        self,
        cfg: MishGLUGateConfig,
        overrides: MishGLUGateConfig | None = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_parallel_constructor(type(self), cfg, overrides)
        self.cfg: MishGLUGateConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate_bound_config(self.cfg)
        self.placement = self.cfg.placement
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.projection_dim = self.cfg.projection_width(self.output_dim)
        self.activation = ActivationOptions.MISH
        self.option = LayerGateOptions.MULTIPLIER
        self.model = self._build_gate_model(
            cast(ConfigBase, self.cfg.model_config), self.input_dim, self.projection_dim
        )

    def forward(self, current: Tensor, *, source: Tensor) -> Tensor:
        projection = self._project(current, source)
        gate = self.effective_values(projection)
        return current * gate

    def effective_values(self, gate_output: Tensor) -> Tensor:
        return self.activation(gate_output)
