from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch

from emperor._validation import (
    DistributedForward,
    RecurrentSequenceLayout,
    RecurrentSlotLayout,
)
from emperor.layers._composition.recurrent.variants.standard.step import (
    StandardRecurrentStep,
)
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from typing import Protocol

    from torch import Tensor

    from emperor.nn import Module

    class _ExpertSequence(Protocol):
        def forward_sequence(self, hidden: Tensor) -> LayerState: ...


class ReasoningStep(StandardRecurrentStep):
    """Keep caller loss and residual history outside private reasoning steps."""

    isolate_caller_state = True

    def _call_transition_block(
        self,
        block: Module,
        state: LayerState,
        *,
        complete_prefix: bool = False,
        role: str = "block_config",
    ) -> LayerState:
        hidden = state.hidden
        axis = self._batch_axis(hidden)
        if (
            hidden.ndim == 3
            and self.compressor is None
            and hasattr(block, "uses_soft_moe")
            and callable(getattr(block, "forward_sequence", None))
        ):
            return self.__expert_sequence(block, state, axis)
        layout = (
            RecurrentSlotLayout.bind(hidden.size(1 - axis), batch_first=axis == 0)
            if hidden.ndim == 3
            else nullcontext()
        )
        with layout:
            return super()._call_transition_block(
                block, state, complete_prefix=complete_prefix, role=role
            )

    def __expert_sequence(
        self, block: Module, state: LayerState, axis: int
    ) -> LayerState:
        # The expert model's own sequence adapter chooses rows, grouped
        # examples, or soft slots. Never route padding as evidence.
        first = state.hidden.movedim(axis, 0)
        layout = RecurrentSequenceLayout(replace(state, hidden=first))
        padding = layout.token_padding_mask()
        process = cast("_ExpertSequence", block).forward_sequence
        if padding is None or not padding.any():
            with RecurrentSlotLayout.bind(first.size(1), batch_first=True):
                result = process(first)
            values, cost = result.hidden, result.loss
        else:
            DistributedForward.check_conditional(block)
            rows: list[Tensor] = []
            cost = None
            for tokens, mask in zip(first, padding, strict=True):
                positions = (~mask).nonzero().flatten()
                # Keep the zero derivative of an empty row for methods that
                # differentiate their state locally. No padded token is routed.
                restored = tokens.masked_fill(mask.unsqueeze(-1), 0)
                if positions.numel():
                    active = tokens.index_select(0, positions).unsqueeze(0)
                    with RecurrentSlotLayout.bind(active.size(1), batch_first=True):
                        result = process(active)
                    restored = restored.index_copy(0, positions, result.hidden[0])
                    cost = LayerState.sum_losses(cost, result.loss)
                rows.append(restored)
            values = torch.stack(rows)
        output = replace(
            state,
            hidden=values.movedim(0, axis),
            loss=LayerState.sum_losses(state.loss, cost),
        )
        self.VALIDATOR.validate_transition_output(
            output, state.hidden, state.hidden.size(-1)
        )
        return output
