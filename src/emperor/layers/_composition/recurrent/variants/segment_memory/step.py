from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import ConfigurationVisit, RecurrentSequenceLayout
from emperor.layers._composition.recurrent.validation.segment_memory import (
    SegmentMemoryValidator,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._composition.recurrent.variants.segment_memory.config import (
    SegmentMemoryRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.segment_memory.state import (
    SegmentMemoryState,
    SegmentScanState,
)
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.variants.standard import (
        StandardRecurrentState,
    )


class SegmentMemoryStep(ReasoningStep):
    """One outer step scans all segments, always starting from fresh read slots."""

    VALIDATOR = SegmentMemoryValidator

    def __init__(self, cfg: SegmentMemoryRecurrentConfig) -> None:
        super().__init__(cfg)
        self.requires_sequence_input = True
        self.segment_length = cfg.segment_length
        self.detach_memory = cfg.detach_memory_flag
        self.native_sequence = cfg.native_sequence_block()
        self.mix_rows = (
            not self.native_sequence
            if cfg.pointwise_mixing_flag is None
            else cfg.pointwise_mixing_flag
        )
        self.implicit_causal = any(
            getattr(visit.config, "causal_attention_mask_flag", False)
            for visit in ConfigurationVisit.walk(cfg.block_config, "block_config")
        )
        width = cast(int, cfg.output_dim)
        self.initial_memory = nn.Parameter(
            torch.randn(cfg.memory_slots, width) * width**-0.5
        )

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> SegmentScanState:
        hidden = state.hidden
        axis = self._batch_axis(hidden)
        first = hidden.movedim(axis, 0)
        layout = RecurrentSequenceLayout(replace(state, hidden=first))
        padding = layout.token_padding_mask()
        causal = layout.requires_prefixes(
            self.implicit_causal or hasattr(state, "target_attention_mask")
        )
        validator = cast(type[SegmentMemoryValidator], self.VALIDATOR)
        validator.validate_scan(
            cast(SegmentMemoryRecurrentConfig, self.cfg), first, padding, causal
        )
        return SegmentScanState(
            hidden=hidden,
            fixed_input=hidden,
            context_state=state,
            transition_index=0,
            loss=state.loss if include_caller_loss else None,
            residual_state=self.pipeline.new_recurrent_residual_state(hidden),
            padding=padding,
            causal=causal,
        )

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> LayerState:
        recurrent_state = cast(SegmentScanState, recurrent_state)
        hidden = recurrent_state.hidden
        axis = self._batch_axis(hidden)
        padding = recurrent_state.padding
        mask = None if padding is None else padding.movedim(0, axis).unsqueeze(-1)
        if mask is not None:
            hidden = hidden.masked_fill(mask, 0)
        result = self.pipeline.process_recurrent_transition(
            recurrent_state.layer_state_for_transition(hidden),
            run_model=partial(
                self.__scan, padding=padding, causal=recurrent_state.causal
            ),
            recurrent_state=recurrent_state,
            target_state=target_state,
            previous_hidden=hidden,
        )
        if mask is not None:
            result = replace(result, hidden=result.hidden.masked_fill(mask, 0))
        return result

    def __scan(
        self, state: LayerState, *, padding: Tensor | None, causal: bool
    ) -> LayerState:
        axis = self._batch_axis(state.hidden)
        hidden = state.hidden.movedim(axis, 0)
        memory = self.initial_memory.to(hidden).expand(hidden.size(0), -1, -1)
        emitted: list[Tensor] = []
        loss = state.loss
        for start in range(0, hidden.size(1), self.segment_length):
            end = start + self.segment_length
            segment = SegmentMemoryState(
                memory=memory,
                content=hidden[:, start:end],
                padding=None if padding is None else padding[:, start:end],
                causal=causal,
                batch_axis=axis,
            )
            inputs, segment_padding = segment.augmented_input(self.mix_rows)
            if self.native_sequence:
                context = segment.transition_input(state, inputs, segment_padding)
                result = self._run_block(context)
            else:
                result = self.__process_rows(inputs, segment_padding, axis)
            content, writes = segment.split_output(result.hidden)
            emitted.append(content)
            memory = writes.detach() if self.detach_memory else writes
            loss = LayerState.sum_losses(loss, result.loss)
        return replace(
            state, hidden=torch.cat(emitted, dim=1).movedim(0, axis), loss=loss
        )

    def __process_rows(
        self, inputs: Tensor, padding: Tensor | None, axis: int
    ) -> LayerState:
        rows = inputs.reshape(-1, inputs.size(-1))
        active = None
        if padding is not None:
            # Read and write slots are always valid, even for an empty example.
            active = (~padding).flatten().nonzero().flatten()
            rows = rows.index_select(0, active)
        result = self._run_block(LayerState(rows))
        values = result.hidden
        if active is not None:
            full = torch.zeros_like(inputs).reshape(-1, inputs.size(-1))
            values = full.index_copy(0, active, values)
        return LayerState(values.reshape_as(inputs).movedim(0, axis), loss=result.loss)
