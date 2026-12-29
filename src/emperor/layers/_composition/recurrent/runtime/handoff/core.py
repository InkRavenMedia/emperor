from __future__ import annotations

from contextlib import ExitStack, nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, Generic, cast

import torch

from emperor._validation import DistributedForward
from emperor.layers._composition.recurrent.runtime.handoff.results import (
    RecurrentBranchBlend,
)
from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
    RecurrentBranchExecutionPlan,
    RecurrentNestedSmoothHandoffExecutionPlan,
    RecurrentSmoothHandoffExecutionPlan,
)
from emperor.layers._composition.recurrent.runtime.runtime_state import (
    RecurrentRuntimeStateGuard,
)
from emperor.layers._composition.recurrent.runtime.step import (
    RecurrentStateT,
    RecurrentStep,
)
from emperor.layers._composition.recurrent.validation.runtime import (
    RecurrentRuntimeValidator,
)
from emperor.layers._state import LayerState
from emperor.monitoring import MonitorMethodBindings
from emperor.nn import ForwardSchedule
from emperor.supervision import SupervisionContext

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from torch import nn

    from emperor.layers._composition.recurrent.runtime.iteration_schedule import (
        RecurrentIterationExecutionPlan,
        RecurrentIterationSchedule,
    )


class RecurrentDepthHandoff(Generic[RecurrentStateT]):
    VALIDATOR = RecurrentRuntimeValidator

    def __init__(
        self, step: RecurrentStep[RecurrentStateT], schedule: RecurrentIterationSchedule
    ) -> None:
        self.step = step
        self.schedule = schedule
        self.__runtime_state_guard = RecurrentRuntimeStateGuard()

    def run(
        self,
        state: LayerState,
        runtime_modules: Callable[[], Iterable[nn.Module]],
    ) -> LayerState:
        self.step.validate_input_layout(state)
        if self.step.has_conditional_transitions(self.schedule):
            DistributedForward.check_modules(runtime_modules())
        original_state = replace(state)
        try:
            with (
                self.__runtime_state_guard.rollback_handoff_on_failure(
                    runtime_modules()
                ),
                ForwardSchedule.once_per_recurrent_run(),
            ):
                with MonitorMethodBindings.defer_observations(
                    self.step.pipeline.halting.model
                ):
                    result = self.__run_depths(state, runtime_modules)
                    state.commit_recurrent_output(result)
                # Publish observations before recording a successful forward.
                self.schedule.record_successful_forward()
                return state
        except BaseException:
            state.commit_recurrent_output(original_state)
            raise

    def __run_depths(
        self,
        state: LayerState,
        runtime_modules: Callable[[], Iterable[nn.Module]],
    ) -> LayerState:
        transitioning = self.schedule.transitioning
        if self.step.isolate_caller_state and state.residual_state is not None:
            state = replace(state, residual_state=None)
        growth = self.step.sequence_expansion
        if growth is not None and growth.policy is not None and growth.policy.on_entry:
            state = growth.grow(replace(state), 1)
        defer_loss = transitioning or self.step.isolate_caller_state
        initial = self.step.initialize_recurrent_state(
            state, include_caller_loss=not defer_loss
        )
        initial = replace(initial, fixed_input_source=state)
        if not transitioning:
            branch = self.schedule.stable_branch
            initial = replace(initial, transition_limit=branch.transition_count)
            result = self.step.finalize(self.__run_steps(initial, branch))
        else:
            result = self.__run_depth_plan(
                initial, self.schedule.execution_plan(), runtime_modules
            )
        if defer_loss:
            return replace(result, loss=LayerState.sum_losses(state.loss, result.loss))
        return result

    def __run_depth_plan(
        self,
        recurrent_state: RecurrentStateT,
        plan: RecurrentIterationExecutionPlan,
        runtime_modules: Callable[[], Iterable[nn.Module]],
    ) -> LayerState:
        if not isinstance(plan, RecurrentNestedSmoothHandoffExecutionPlan):
            self.VALIDATOR.validate_branched_handoff(plan)
            plan = cast(RecurrentSmoothHandoffExecutionPlan, plan)
        scope = SupervisionContext.current()
        with (
            scope.recurrence.handoff(plan.transition_weight)
            if scope is not None
            else nullcontext()
        ):
            if isinstance(plan, RecurrentNestedSmoothHandoffExecutionPlan):
                return self.__run_nested_depths(recurrent_state, plan)
            return self.__run_branched_depths(recurrent_state, plan, runtime_modules)

    def __run_steps(
        self,
        recurrent_state: RecurrentStateT,
        branch: RecurrentBranchExecutionPlan,
        observe_transitions: bool = True,
    ) -> RecurrentStateT:
        scope = SupervisionContext.current()
        isolated = False
        with ExitStack() as stack:
            while (
                recurrent_state.transition_index < branch.transition_count
                and not recurrent_state.all_items_halted
            ):
                if branch.starts_gradient_suffix(recurrent_state.transition_index):
                    recurrent_state = recurrent_state.start_gradient_suffix()
                transition_index = recurrent_state.transition_index
                tracks_gradients = branch.tracks_gradients(transition_index)
                active = nullcontext()
                if scope is not None:
                    halted = self.step.halted_positions(recurrent_state)
                    if not isolated and halted is not None and scope.view_count > 1:
                        task = scope.task_indices(halted.size(0))
                        if task is not None and halted[task].all():
                            # A longer reference trajectory must not advance
                            # the ordinary run's buffers, schedules or RNG.
                            stack.enter_context(
                                self.__runtime_state_guard.isolate_provisional_branch(
                                    self.step
                                )
                            )
                            isolated = True
                    answer = (
                        transition_index // self.schedule.transitions_per_iteration + 1
                    )
                    active = scope.recurrence.advancing(answer, halted, scope.layout)
                with branch.gradient_context(transition_index), active:
                    recurrent_state = self.step(
                        recurrent_state, tracks_gradients, observe_transitions
                    )
        return recurrent_state

    def __run_nested_depths(
        self,
        recurrent_state: RecurrentStateT,
        plan: RecurrentNestedSmoothHandoffExecutionPlan,
    ) -> LayerState:
        recurrent_state = replace(
            recurrent_state, transition_limit=plan.target_branch.transition_count
        )
        recurrent_state = self.__run_steps(recurrent_state, plan.source_branch)
        source_result = self.step.finalize(recurrent_state)
        if recurrent_state.all_items_halted:
            return source_result
        source_transition_index = recurrent_state.transition_index
        scope = SupervisionContext.current()
        if scope is not None:
            scope.recurrence.continue_target()
        recurrent_state = self.__run_steps(recurrent_state, plan.target_branch)
        if recurrent_state.transition_index == source_transition_index:
            return source_result
        target_result = self.step.finalize(recurrent_state)
        return RecurrentBranchBlend(plan.transition_weight).combine(
            source_result, target_result
        )

    def __run_branched_depths(
        self,
        recurrent_state: RecurrentStateT,
        plan: RecurrentSmoothHandoffExecutionPlan,
        runtime_modules: Callable[[], Iterable[nn.Module]],
    ) -> LayerState:
        common_prefix = RecurrentBranchExecutionPlan(
            transition_count=plan.common_prefix_transition_count,
            no_gradient_transition_count=plan.common_prefix_transition_count,
        )
        common_state = self.__run_steps(recurrent_state, common_prefix)
        source_result, target_state = self.__run_shared_boundary(
            common_state, plan, runtime_modules
        )
        target_state = replace(
            target_state, transition_limit=plan.target_branch.transition_count
        )
        scope = SupervisionContext.current()
        if scope is not None:
            scope.recurrence.continue_target()
        target_state = self.__run_steps(target_state, plan.target_branch)
        target_result = self.step.finalize(target_state)
        return RecurrentBranchBlend(plan.transition_weight).combine(
            source_result,
            target_result,
            common_prefix=common_state,
        )

    def __run_shared_boundary(
        self,
        recurrent_state: RecurrentStateT,
        plan: RecurrentSmoothHandoffExecutionPlan,
        runtime_modules: Callable[[], Iterable[nn.Module]],
    ) -> tuple[LayerState, RecurrentStateT]:
        source_branch = plan.source_branch
        if source_branch.starts_gradient_suffix(recurrent_state.transition_index):
            recurrent_state = recurrent_state.start_gradient_suffix()
        transition_index = recurrent_state.transition_index
        tracks_gradients = source_branch.tracks_gradients(transition_index)
        with source_branch.gradient_context(transition_index):
            target_state = self.step.fork(recurrent_state)
            scope = SupervisionContext.current()
            if scope is not None:
                recurrent_state = scope.recurrence.begin_shared(
                    self.step,
                    recurrent_state,
                    tracks_gradients,
                    answer=transition_index // self.schedule.transitions_per_iteration
                    + 1,
                )
            packed = (
                target_state.output_hidden.shape != recurrent_state.output_hidden.shape
            )
            if packed:
                target_state = self.step.fork(recurrent_state)
            output_state = self.step.compute_output(
                recurrent_state, target_state=target_state
            )
            with self.__runtime_state_guard.isolate_provisional_branch(
                runtime_modules()
            ):
                source_result = self.__run_provisional_source(
                    recurrent_state, output_state, source_branch, tracks_gradients
                )
        if packed:
            assert scope is not None
            target_state = scope.recurrence.task_state(
                target_state, output_state.hidden, source_result.hidden
            )
            output_state = scope.recurrence.task_state(
                output_state, output_state.hidden, source_result.hidden
            )
        with torch.no_grad():
            detached_output = replace(
                output_state.detach_recurrent_context(),
                hidden=output_state.hidden.detach(),
                loss=None if output_state.loss is None else output_state.loss.detach(),
            )
            target_state = self.step.update_state(
                target_state, detached_output, tracks_gradients=False
            )
        return source_result, target_state

    def __run_provisional_source(
        self,
        recurrent_state: RecurrentStateT,
        output_state: LayerState,
        source_branch: RecurrentBranchExecutionPlan,
        tracks_gradients: bool,
    ) -> LayerState:
        recurrent_state = replace(
            recurrent_state, transition_limit=source_branch.transition_count
        )
        source_state = self.step.update_state(
            recurrent_state, output_state, tracks_gradients, observe_transition=False
        )
        scope = SupervisionContext.current()
        if scope is not None:
            source_state = scope.recurrence.commit_source(
                self.step, recurrent_state, tracks_gradients, source_state
            )
        source_state = self.step.fork(source_state)
        source_state = self.__run_steps(
            source_state, source_branch, observe_transitions=False
        )
        return self.step.finalize(source_state)
