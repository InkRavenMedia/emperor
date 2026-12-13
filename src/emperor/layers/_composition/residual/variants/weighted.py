"""Weighted residual connection."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.layers._composition.residual.base import (
    ResidualConnectionAbstract,
    ResidualState,
)
from emperor.layers._composition.residual.config import WeightedResidualConfig
from emperor.layers._composition.residual.variants.coefficient import (
    ResidualMixCoefficient,
)
from emperor.layers._options import ActivationOptions

if TYPE_CHECKING:
    from emperor.layers import LayerStackConfig
    from emperor.linears import LinearLayerConfig


class WeightedResidual(ResidualConnectionAbstract):
    def __init__(
        self,
        cfg: WeightedResidualConfig,
        overrides: WeightedResidualConfig | None = None,
    ) -> None:
        super().__init__(cfg, overrides)
        self.coefficient_activation: ActivationOptions = self.cfg.coefficient_activation
        self.model_config = cast(
            "LayerStackConfig | LinearLayerConfig | None", self.cfg.model_config
        )
        self.raw_weight, self.model = ResidualMixCoefficient.build(
            self.model_config,
            self.residual_dim,
            initialize_scalar=self._initial_raw_mix_coefficient,
            build_model=self._build_from_config,
        )

    @staticmethod
    def _initial_raw_mix_coefficient() -> Tensor:
        return torch.tensor(0.0)

    def forward(
        self,
        current: Tensor,
        previous: Tensor,
        residual_state: ResidualState | None = None,
    ) -> Tensor:
        residual_weight = self._resolve_mix_coefficient(current, previous)
        return previous + residual_weight * current

    def _resolve_mix_coefficient(self, current: Tensor, previous: Tensor) -> Tensor:
        raw_weight = ResidualMixCoefficient.raw(self, current, previous)
        if self.coefficient_activation == ActivationOptions.DISABLED:
            return raw_weight
        return self.coefficient_activation(raw_weight)
