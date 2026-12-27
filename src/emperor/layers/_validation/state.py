from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._state import LayerState


class LayerInputValidationMixin:
    @staticmethod
    def validate_input_mask(hidden: Tensor, input_mask: object) -> None:
        if not isinstance(input_mask, torch.Tensor) or input_mask.dtype != torch.bool:
            raise TypeError("Layer input_mask must be a Boolean Tensor.")
        expected_shape = (*hidden.shape[:-1], 1)
        if input_mask.shape != expected_shape or input_mask.device != hidden.device:
            raise ValueError("Layer input_mask must match the input rows and device.")


class LayerStateValidator(LayerInputValidationMixin):
    @classmethod
    def validate_recurrent_shape(
        cls, state: LayerState, previous_hidden: Tensor
    ) -> None:
        if state.hidden.shape != previous_hidden.shape:
            raise ValueError(
                "recurrent block must preserve hidden shape, got candidate "
                f"shape {tuple(state.hidden.shape)} and previous shape {tuple(previous_hidden.shape)}"
            )

    @classmethod
    def validate_recurrent_context(cls, state: LayerState, output: LayerState) -> None:
        if not isinstance(output, type(state)):
            raise TypeError(
                f"Expected {type(state).__name__} to preserve recurrent context, "
                f"got {type(output).__name__}."
            )
        cls.validate_recurrent_masks(state, output)

    @classmethod
    def validate_recurrent_masks(cls, state: LayerState, output: LayerState) -> None:
        for name in state.__dataclass_fields__:
            if not name.endswith("_mask"):
                continue
            previous = getattr(state, name)
            current = getattr(output, name)
            if previous is current:
                continue
            from torch import Tensor

            if not (
                isinstance(previous, Tensor)
                and isinstance(current, Tensor)
                and previous.device == current.device
                and previous.dtype == current.dtype
                and previous.equal(current)
            ):
                raise ValueError(f"Recurrent transition must preserve {name}.")
