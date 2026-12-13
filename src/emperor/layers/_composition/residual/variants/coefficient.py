"""Mixing coefficients shared by the two weighted residual formulas."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.layers._options import ActivationOptions

if TYPE_CHECKING:
    from emperor.layers._composition.residual.variants.weighted import WeightedResidual
    from emperor.layers._composition.residual.variants.weighted_blend import (
        WeightedBlendResidual,
    )


def resolve_mix_coefficient(
    connection: WeightedResidual | WeightedBlendResidual,
    current: Tensor,
    previous: Tensor,
) -> Tensor:
    if connection.model is None:
        connection.VALIDATOR.validate_raw_mix_coefficient(connection.raw_weight)
        raw_coefficient = cast(Tensor, connection.raw_weight)
    else:
        coefficient_input = torch.cat((current, previous), dim=-1)
        raw_coefficient = connection.model.forward_hidden(coefficient_input)

    if connection.coefficient_activation == ActivationOptions.DISABLED:
        return raw_coefficient
    return connection.coefficient_activation(raw_coefficient)
