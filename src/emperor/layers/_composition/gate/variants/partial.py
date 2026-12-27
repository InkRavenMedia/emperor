from typing import cast

import torch
from torch import Tensor

from emperor.config import ConfigBase
from emperor.layers._composition.gate.base import GateCompositionAbstract
from emperor.layers._composition.gate.config import PartialGateConfig
from emperor.layers._options import LayerGateOptions


class PartialGate(GateCompositionAbstract):
    uses_source = True
    composition_label = "PARTIAL_MODULATION"

    def __init__(
        self,
        cfg: PartialGateConfig,
        overrides: PartialGateConfig | None = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_parallel_constructor(type(self), cfg, overrides)
        self.cfg: PartialGateConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate_bound_config(self.cfg)
        self.placement = self.cfg.placement
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.projection_dim = self.cfg.projection_width(self.output_dim)
        self.activation = self.cfg.activation
        self.option = LayerGateOptions.MULTIPLIER
        self.model = self._build_gate_model(
            cast(ConfigBase, self.cfg.model_config), self.input_dim, self.projection_dim
        )
        if self.cfg.zero_init_flag:
            self._zero_final_projection()

    def forward(self, current: Tensor, *, source: Tensor) -> Tensor:
        projection = self._project(current, source)
        gate = self.effective_values(projection)
        selected = current[..., : self.projection_dim]
        remaining = current[..., self.projection_dim :]
        return torch.cat((selected * gate, remaining), dim=-1)

    def effective_values(self, gate_output: Tensor) -> Tensor:
        return 1 + self._activate(gate_output, self.activation)
