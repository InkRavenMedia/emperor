"""Weighted-blend residual connection."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.layers._composition.residual.base import (
    ResidualConnectionAbstract,
    ResidualState,
)
from emperor.layers._composition.residual.config import WeightedBlendResidualConfig
from emperor.layers._composition.residual.variants.coefficient import (
    ResidualMixCoefficient,
)
from emperor.layers._options import ActivationOptions

if TYPE_CHECKING:
    from emperor.layers import LayerStackConfig
    from emperor.linears import LinearLayerConfig


class WeightedBlendResidual(ResidualConnectionAbstract):
    def __init__(
        self,
        cfg: WeightedBlendResidualConfig,
        overrides: WeightedBlendResidualConfig | None = None,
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
        initial_alpha = 0.9
        initial_logit = math.log(initial_alpha / (1.0 - initial_alpha))
        return torch.tensor(initial_logit)

    def forward(
        self,
        current: Tensor,
        previous: Tensor,
        residual_state: ResidualState | None = None,
    ) -> Tensor:
        current_coefficient = self._resolve_mix_coefficient(current, previous)
        previous_coefficient = 1.0 - current_coefficient
        current_contribution = current_coefficient * current
        previous_contribution = previous_coefficient * previous
        return current_contribution + previous_contribution

    def _resolve_mix_coefficient(self, current: Tensor, previous: Tensor) -> Tensor:
        raw_blend = ResidualMixCoefficient.raw(self, current, previous)
        if self.coefficient_activation == ActivationOptions.DISABLED:
            return raw_blend
        return self.coefficient_activation(raw_blend)
