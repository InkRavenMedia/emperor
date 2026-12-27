from __future__ import annotations

from typing import cast

from torch import Tensor

from emperor.config import ConfigBase
from emperor.layers._composition.gate.base import GateCompositionAbstract
from emperor.layers._composition.gate.validation import LayerGateValidator
from emperor.layers._config import GateConfig
from emperor.layers._options import ActivationOptions, LayerGateOptions


class LayerGate(GateCompositionAbstract):
    VALIDATOR = LayerGateValidator

    def __init__(
        self,
        cfg: GateConfig,
        overrides: GateConfig | None = None,
    ) -> None:
        super().__init__()
        if overrides is not None:
            self.VALIDATOR.validate_runtime_config(cfg, overrides, type(cfg))
        self.cfg: GateConfig = self._override_config(cfg, overrides)

        self.VALIDATOR.validate(self)
        self.option = cast(LayerGateOptions, self.cfg.option)
        self.activation: ActivationOptions | None = self.cfg.activation
        self.gate_dim: int | None = self.cfg.gate_dim
        self.model_config = self.cfg.model_config

        self.model = self._build_gate_model(
            cast(ConfigBase, self.model_config), self.gate_dim, self.gate_dim
        )

    def forward(
        self,
        current: Tensor,
    ) -> Tensor:
        gate_output = self._run_gate_model(current, current.shape[-1])
        self.VALIDATOR.validate_gate_output(gate_output, current, self.option)
        gate = self.effective_values(gate_output)
        return self._combine(current, gate)

    def effective_values(self, gate_output: Tensor) -> Tensor:
        return self._activate(gate_output, self.activation)
