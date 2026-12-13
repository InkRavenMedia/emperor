"""Mixing coefficients shared by the two weighted residual formulas."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from collections.abc import Callable

    from emperor.layers import LayerStack, LayerStackConfig
    from emperor.layers._composition.residual.variants.weighted import WeightedResidual
    from emperor.layers._composition.residual.variants.weighted_blend import (
        WeightedBlendResidual,
    )
    from emperor.linears import LinearAbstract, LinearLayerConfig
    from emperor.nn import Module


class ResidualMixCoefficient:
    """Choose one coefficient source and leave its parameters on the residual."""

    @staticmethod
    def build(
        model_config: LayerStackConfig | LinearLayerConfig | None,
        residual_dim: int | None,
        *,
        initialize_scalar: Callable[[], Tensor],
        build_model: Callable[..., Module | None],
    ) -> tuple[nn.Parameter | None, LayerStack | LinearAbstract | None]:
        if model_config is None:
            return nn.Parameter(initialize_scalar()), None
        width = cast(int, residual_dim)
        model = build_model(model_config, input_dim=width * 2, output_dim=width)
        return None, cast("LayerStack | LinearAbstract", model)

    @staticmethod
    def raw(
        connection: WeightedResidual | WeightedBlendResidual,
        current: Tensor,
        previous: Tensor,
    ) -> Tensor:
        if connection.model is None:
            connection.VALIDATOR.validate_raw_mix_coefficient(connection.raw_weight)
            return cast(Tensor, connection.raw_weight)
        coefficient_input = torch.cat((current, previous), dim=-1)
        return connection.model.forward_hidden(coefficient_input)
