from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor
from torch.nn.functional import cross_entropy

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.validation.call_stack import (
    CallStackValidator,
)
from emperor.layers._composition.recurrent.variants.call_stack.config import (
    CallStackRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.call_stack.state import (
    CallStackLayerState,
    CallStackOutput,
    CallStackSnapshot,
    CallStackState,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._state import LayerState, MaskedSequenceLayerState

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
        RecurrentIterationSchedule,
    )
    from emperor.layers._composition.recurrent.variants.standard import (
        StandardRecurrentState,
    )


class CallStackStep(ReasoningStep):
    """Read the visible frame, process one instruction and commit its stack action."""

    VALIDATOR = CallStackValidator

    def __init__(self, cfg: CallStackRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        self.capacity = cfg.max_stack_depth
        self.pooled = cfg.pooled_frames_flag
        self.teacher_forcing = cfg.teacher_forcing_probability
        self.action_loss_weight = cfg.action_loss_weight
        self.controller = RecurrentProjection(cfg.controller_config, width, 4)
        self.frame = RecurrentProjection(cfg.frame_config, width, width)
        self.actuator = (
            None
            if cfg.actuator_config is None
            else RecurrentProjection(cfg.actuator_config, width, width)
        )

    def has_conditional_transitions(self, schedule: RecurrentIterationSchedule) -> bool:
        # A PUSH or valid POP also conditionally invokes a learned role.
        return True

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> CallStackState:
        config = cast(CallStackRecurrentConfig, self.cfg)
        validator = cast(type[CallStackValidator], self.VALIDATOR)
        fixed = state.hidden
        first = fixed.movedim(self._batch_axis(fixed), 0)
        layout = RecurrentSequenceLayout(replace(state, hidden=first))
        padding = layout.token_padding_mask()
        causal = layout.requires_prefixes(hasattr(state, "target_attention_mask"))
        validator.validate_layout(config, first, padding, causal)
        hints = write_mask = None
        context = state
        if isinstance(state, CallStackLayerState):
            hints, write_mask = state.action_hints, state.write_mask
            validator.validate_task(
                first, cast(int, config.max_steps), hints, write_mask, self.training
            )
            # The processor never receives action labels, write schedules or old frames.
            context = replace(state, action_hints=None, write_mask=None, stack=None)
        valid = (
            torch.ones(first.shape[:-1], dtype=torch.bool, device=fixed.device)
            if padding is None
            else ~padding
        )
        stack = CallStackSnapshot.empty(first, valid, self.capacity, self.pooled)
        return CallStackState(
            fixed_input=fixed,
            hidden=torch.zeros_like(fixed),
            context_state=context,
            transition_index=0,
            loss=state.loss if include_caller_loss else None,
            all_items_halted=bool(stack.complete.all()),
            stack=stack,
            valid=valid,
            action_hints=hints,
            write_mask=write_mask,
        )

    @staticmethod
    def _pool(values: Tensor, valid: Tensor) -> Tensor:
        if values.ndim == 2:
            return values
        maximum = values.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        return maximum.masked_fill(~valid.any(1, keepdim=True), 0)

    def _choose(
        self, current: CallStackState, logits: Tensor
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        stack = current.stack
        validator = cast(type[CallStackValidator], self.VALIDATOR)
        validator.validate_decision(logits)
        full = stack.depth == self.capacity
        illegal = torch.zeros_like(logits, dtype=torch.bool)
        illegal[:, stack.PUSH] = full
        illegal[:, stack.STOP] = stack.depth != 0
        action = logits.masked_fill(illegal, -torch.inf).argmax(-1)
        blocked = full & (logits.argmax(-1) == stack.PUSH)
        if current.action_hints is None:
            return action, blocked, None
        hints = current.action_hints[:, current.transition_index]
        supervised = ~stack.complete & (hints >= 0)
        loss = None
        if self.action_loss_weight and supervised.any():
            scores = logits[supervised].to(
                torch.promote_types(logits.dtype, torch.float32)
            )
            loss = self.action_loss_weight * cross_entropy(scores, hints[supervised])
        if self.teacher_forcing:
            forced = supervised
            if self.teacher_forcing < 1:
                forced = supervised & (
                    torch.rand(hints.shape, device=hints.device) < self.teacher_forcing
                )
            validator.validate_forced_actions(hints, forced, stack.depth, full)
            action = torch.where(forced, hints, action)
            blocked = blocked & ~forced
        return action, blocked, loss

    def _operands_for_next_call(
        self, stack: CallStackSnapshot, action: Tensor, candidate: Tensor, valid: Tensor
    ) -> tuple[Tensor | None, Tensor]:
        frame = None
        if (~stack.complete & (action == stack.PUSH)).any():
            values = self.frame(candidate).to(candidate.dtype)
            values = values.masked_fill(~valid.unsqueeze(-1), 0)
            frame = self._pool(values, valid) if self.pooled else values
        pop = ~stack.complete & (action == stack.POP) & (stack.depth > 0)
        returned = torch.zeros_like(candidate)
        if pop.any():
            values = (
                candidate
                if self.actuator is None
                else self.actuator(candidate).to(candidate.dtype)
            )
            returning = pop.reshape(pop.size(0), *((1,) * (valid.ndim - 1))) & valid
            returned = values.masked_fill(~returning.unsqueeze(-1), 0)
        return frame, returned

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> CallStackOutput:
        current = cast(CallStackState, recurrent_state)
        axis = self._batch_axis(current.fixed_input)
        active = ~current.stack.complete
        valid = current.valid & active.view(-1, *((1,) * (current.valid.ndim - 1)))
        operands = current.stack.operands(
            current.fixed_input.movedim(axis, 0), valid
        ).movedim(0, axis)
        inputs = current.layer_state_for_transition(operands)
        if (
            isinstance(inputs, CallStackLayerState)
            and inputs.key_padding_mask is not None
        ):
            inputs = MaskedSequenceLayerState(
                operands, loss=inputs.loss, key_padding_mask=inputs.key_padding_mask
            )
        # Residuals, when enabled, receive the same operands as the processor.
        output = self.pipeline.process_recurrent_transition(
            inputs,
            run_model=self._run_block,
            recurrent_state=current,
            previous_hidden=operands,
            target_state=target_state,
        )
        cast(type[CallStackValidator], self.VALIDATOR).validate_candidate(
            output.hidden, operands, operands.size(-1)
        )
        candidate = output.hidden.movedim(axis, 0).masked_fill(~valid.unsqueeze(-1), 0)
        logits = self.controller(self._pool(candidate, valid))
        action, blocked, supervision = self._choose(current, logits)
        frame, returned = self._operands_for_next_call(
            current.stack, action, candidate, valid
        )
        stack = current.stack.advance(
            action,
            logits,
            frame,
            returned,
            blocked,
            current.transition_index + 1 == current.transition_limit,
        )
        writes = valid
        if current.write_mask is not None:
            writes = writes & current.write_mask[:, current.transition_index]
        table = torch.where(
            writes.unsqueeze(-1), candidate, current.hidden.movedim(axis, 0)
        )
        return CallStackOutput(
            hidden=table.movedim(0, axis),
            loss=LayerState.sum_losses(output.loss, supervision),
            stack=stack,
        )

    def update_state(
        self,
        recurrent_state: StandardRecurrentState,
        output_state: LayerState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> CallStackState:
        output = cast(CallStackOutput, output_state)
        public = replace(
            recurrent_state.context_state,
            hidden=output.hidden,
            loss=output.loss,
            halting_state=None,
        )
        updated = super().update_state(
            recurrent_state, public, tracks_gradients, observe_transition
        )
        return replace(
            cast(CallStackState, updated),
            stack=output.stack,
            all_items_halted=bool(output.stack.complete.all()),
        )

    def finalize(self, recurrent_state: StandardRecurrentState) -> LayerState:
        output = super().finalize(recurrent_state)
        if isinstance(output, CallStackLayerState):
            output.stack = cast(CallStackState, recurrent_state).stack
        return output
