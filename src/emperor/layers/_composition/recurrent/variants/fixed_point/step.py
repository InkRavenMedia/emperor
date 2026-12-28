from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.runtime.runtime_state import (
    RecurrentRuntimeStateGuard,
)
from emperor.layers._composition.recurrent.validation.fixed_point import (
    FixedPointValidator,
)
from emperor.layers._composition.recurrent.variants.fixed_point.config import (
    DampedFixedPointSolverConfig,
    FixedPointRecurrentConfig,
)
from emperor.layers._composition.recurrent.variants.fixed_point.solver import (
    DampedFixedPointSolver,
)
from emperor.layers._composition.recurrent.variants.fixed_point.state import (
    FixedPointLayerState,
    FixedPointState,
)
from emperor.layers._composition.recurrent.variants.reasoning import (
    ReasoningStep,
)

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
        RecurrentIterationSchedule,
    )
    from emperor.layers._composition.recurrent.variants.standard.state import (
        StandardRecurrentState,
    )
    from emperor.layers._state import LayerState


class FixedPointStep(ReasoningStep):
    VALIDATOR = FixedPointValidator
    initial_state: Tensor

    def __init__(self, cfg: FixedPointRecurrentConfig) -> None:
        super().__init__(cfg)
        self.register_buffer(
            "initial_state",
            FixedPointState.new_initial_buffer(
                cast(int, cfg.output_dim), cfg.initialization_standard_deviation
            ),
        )
        self.solver = DampedFixedPointSolver(
            cfg.solver_config or DampedFixedPointSolverConfig()
        )

    def has_conditional_transitions(self, schedule: RecurrentIterationSchedule) -> bool:
        return schedule.maximum_tracked_updates > 1

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> FixedPointState:
        cast(type[FixedPointValidator], self.VALIDATOR).validate_repeatable(self)
        source = state.hidden
        hidden = self.initial_state.to(source).expand_as(source)
        first = hidden.movedim(self._batch_axis(hidden), 0)
        layout = RecurrentSequenceLayout(replace(state, hidden=first))
        cast(type[FixedPointValidator], self.VALIDATOR).validate_causality(
            layout.requires_prefixes(False)
        )
        padding = layout.token_padding_mask()
        return FixedPointState(
            fixed_input=source,
            hidden=hidden,
            transition_index=0,
            context_state=state,
            loss=None,
            status=self.solver.initialize(first),
            padding=padding,
            residual_state=self.pipeline.new_recurrent_residual_state(hidden),
        )

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> LayerState:
        recurrent_state = cast(FixedPointState, recurrent_state)
        # A map probe only contributes its own cost. Finalization selects the last one.
        source = replace(recurrent_state, loss=None)
        with RecurrentRuntimeStateGuard.repeatable_map(self):
            proposal = super().compute_output(source)
        cast(type[FixedPointValidator], self.VALIDATOR).validate_proposal(
            source.hidden, proposal.hidden
        )
        return replace(proposal, hidden=proposal.hidden + source.fixed_input)

    def update_state(
        self,
        recurrent_state: StandardRecurrentState,
        output_state: LayerState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> FixedPointState:
        recurrent_state = cast(FixedPointState, recurrent_state)
        axis = self._batch_axis(recurrent_state.hidden)
        value, status = self.solver(
            recurrent_state.hidden.movedim(axis, 0),
            output_state.hidden.movedim(axis, 0),
            recurrent_state.status,
            recurrent_state.padding,
            tracks_gradients,
        )
        answer = replace(output_state, hidden=value.movedim(0, axis))
        updated = super().update_state(
            recurrent_state, answer, tracks_gradients, observe_transition
        )
        return replace(
            cast(FixedPointState, updated),
            status=status,
            all_items_halted=bool(status.finished.all()),
        )

    def finalize(self, recurrent_state: StandardRecurrentState) -> LayerState:
        recurrent_state = cast(FixedPointState, recurrent_state)
        result = super().finalize(recurrent_state)
        if isinstance(result, FixedPointLayerState):
            result.equilibrium = recurrent_state.status
        return result
