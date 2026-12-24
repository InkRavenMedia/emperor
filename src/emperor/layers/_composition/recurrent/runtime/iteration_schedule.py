from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from emperor.layers._composition.recurrent.config import (
    HierarchicalReasoningModelRecurrentConfig,
    RecurrentCompositionConfig,
    RecurrentLayerConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.layers._composition.recurrent.validation.iteration_schedule import (
    RecurrentIterationScheduleValidator,
)
from emperor.nn import ForwardSchedule, ForwardScheduleCounterOptions


@dataclass(frozen=True)
class RecurrentIterationScheduleSnapshot:
    iteration_unit: str
    initial_iterations: int
    maximum_iterations: int
    active_iterations: int
    maximum_transition_count: int
    active_transition_count: int
    gradient_transition_count: int | None
    no_gradient_transition_count: int
    iteration_increment: int
    forward_calls_before_iteration_increment: int
    forward_call_progress: int
    complete: bool
    smooth_iteration_growth: bool
    settled_iterations: int
    transitioning: bool
    transition_source_iterations: int | None
    transition_target_iterations: int | None
    transition_forward_index: int | None
    transition_forward_count: int
    transition_weight: float


@dataclass(frozen=True)
class RecurrentBranchExecutionPlan:
    transition_count: int
    no_gradient_transition_count: int

    def has_active_step(self, transition_index: int, all_items_halted: bool) -> bool:
        has_remaining_steps = transition_index < self.transition_count
        has_active_items = not all_items_halted
        return has_remaining_steps and has_active_items

    def starts_gradient_suffix(self, transition_index: int) -> bool:
        has_no_gradient_prefix = self.no_gradient_transition_count > 0
        is_first_gradient_step = transition_index == self.no_gradient_transition_count
        return has_no_gradient_prefix and is_first_gradient_step

    @staticmethod
    def gradient_context_for_step(
        tracks_gradients: bool,
    ) -> AbstractContextManager[None]:
        if tracks_gradients:
            return nullcontext()
        return torch.no_grad()

    def gradient_context(self, transition_index: int) -> AbstractContextManager[None]:
        return self.gradient_context_for_step(self.tracks_gradients(transition_index))

    def tracks_gradients(self, transition_index: int) -> bool:
        return transition_index >= self.no_gradient_transition_count


@dataclass(frozen=True)
class RecurrentIterationExecutionPlan:
    target_branch: RecurrentBranchExecutionPlan


@dataclass(frozen=True)
class RecurrentSmoothHandoffExecutionPlan(RecurrentIterationExecutionPlan):
    common_prefix_transition_count: int
    source_branch: RecurrentBranchExecutionPlan
    transition_weight: float


@dataclass(frozen=True)
class RecurrentNestedSmoothHandoffExecutionPlan(RecurrentIterationExecutionPlan):
    source_branch: RecurrentBranchExecutionPlan
    transition_weight: float


@dataclass(frozen=True)
class _RecurrentIterationRuntime:
    settled_iterations: int
    active_iterations: int
    active_transition_count: int
    no_gradient_transition_count: int
    complete: bool

    def branch_plan(self) -> RecurrentBranchExecutionPlan:
        return RecurrentBranchExecutionPlan(
            transition_count=self.active_transition_count,
            no_gradient_transition_count=self.no_gradient_transition_count,
        )


@dataclass(frozen=True)
class _RecurrentSmoothHandoffRuntime(_RecurrentIterationRuntime):
    source_iterations: int
    target_iterations: int
    transition_forward_index: int
    transition_weight: float


class RecurrentIterationSchedule(nn.Module):
    VALIDATOR = RecurrentIterationScheduleValidator

    def __init__(self, config: RecurrentCompositionConfig) -> None:
        super().__init__()
        self.cfg = config
        self.VALIDATOR.validate_config(self.cfg)
        if isinstance(self.cfg, RecurrentLayerConfig):
            self.iteration_unit = "transition"
            self.maximum_iterations: int = self.cfg.max_steps
            self.transitions_per_iteration: int = 1
            self.__default_gradient_transition_count: int | None = None
        elif isinstance(self.cfg, TinyRecursiveModelRecurrentConfig):
            self.iteration_unit = "answer_cycle"
            self.maximum_iterations = self.cfg.answer_update_count
            self.transitions_per_iteration = (
                self.cfg.latent_updates_per_answer_update + 1
            )
            self.__default_gradient_transition_count = self.transitions_per_iteration
        elif isinstance(self.cfg, HierarchicalReasoningModelRecurrentConfig):
            self.iteration_unit = "high_cycle"
            self.maximum_iterations = self.cfg.high_cycles
            self.transitions_per_iteration = self.cfg.low_cycles + 1
            self.__default_gradient_transition_count = 2
        else:
            raise TypeError(
                "recurrent iteration schedules require a concrete recurrent config, "
                f"got {type(self.cfg).__name__}."
            )
        self.maximum_transition_count = (
            self.maximum_iterations * self.transitions_per_iteration
        )
        self.initial_iterations: int = self.cfg.initial_iterations
        self.gradient_transition_count = self.cfg.gradient_transition_count
        self.iteration_increment: int = self.cfg.iteration_increment
        self.forward_calls_before_iteration_increment: int = (
            self.cfg.forward_calls_before_iteration_increment
        )
        self.smooth_iteration_growth = self.cfg.smooth_iteration_growth_flag is True
        self.transition_forward_count = (
            self.forward_calls_before_iteration_increment // 2
            if self.smooth_iteration_growth
            else 0
        )
        self.__configured_no_gradient_transition_count = (
            self.cfg.no_gradient_transition_count
        )
        self.__full_gradient_smooth_handoff = (
            self.smooth_iteration_growth
            and self.__configured_no_gradient_transition_count == 0
            and self.gradient_transition_count is None
        )
        self.__saturation_progress = self.__compute_saturation_progress()

        self.register_buffer(
            "forward_call_progress",
            torch.zeros((), dtype=torch.long),
            persistent=True,
        )
        self.register_load_state_dict_pre_hook(self.__prepare_checkpoint)
        self.schedule = ForwardSchedule(self)

    def __compute_saturation_progress(self) -> int:
        remaining_iterations = self.maximum_iterations - self.initial_iterations
        if remaining_iterations <= 0:
            return 0
        if self.smooth_iteration_growth:
            return (
                remaining_iterations * self.forward_calls_before_iteration_increment
                + self.transition_forward_count
            )
        remaining_iterations_with_rounding_offset = (
            remaining_iterations + self.iteration_increment - 1
        )
        required_increments = (
            remaining_iterations_with_rounding_offset // self.iteration_increment
        )
        return required_increments * self.forward_calls_before_iteration_increment

    def __active_iterations_for_progress(self, progress: int) -> int:
        completed_increments = progress // self.forward_calls_before_iteration_increment
        scheduled_iterations = (
            self.initial_iterations + completed_increments * self.iteration_increment
        )
        return min(self.maximum_iterations, scheduled_iterations)

    def __runtime_for_progress(self, progress: int) -> _RecurrentIterationRuntime:
        if self.smooth_iteration_growth:
            return self.__smooth_runtime_for_progress(progress)
        return self.__stable_runtime(
            self.__active_iterations_for_progress(progress),
        )

    def __smooth_runtime_for_progress(
        self,
        progress: int,
    ) -> _RecurrentIterationRuntime:
        cadence = self.forward_calls_before_iteration_increment
        if progress < cadence:
            return self.__stable_runtime(self.initial_iterations)

        growth_interval = progress // cadence
        interval_offset = progress % cadence
        source_depth = min(
            self.maximum_iterations,
            self.initial_iterations + growth_interval - 1,
        )
        if (
            source_depth < self.maximum_iterations
            and interval_offset < self.transition_forward_count
        ):
            return self.__handoff_runtime(
                source_depth, transition_index=interval_offset + 1
            )
        return self.__stable_runtime(
            min(self.maximum_iterations, source_depth + 1),
        )

    def __handoff_runtime(
        self, source_depth: int, transition_index: int
    ) -> _RecurrentSmoothHandoffRuntime:
        target_depth = source_depth + 1
        active_transition_count = target_depth * self.transitions_per_iteration
        return _RecurrentSmoothHandoffRuntime(
            settled_iterations=source_depth,
            active_iterations=target_depth,
            active_transition_count=active_transition_count,
            no_gradient_transition_count=(
                self.__no_gradient_transition_count(active_transition_count)
            ),
            complete=False,
            source_iterations=source_depth,
            target_iterations=target_depth,
            transition_forward_index=transition_index,
            transition_weight=transition_index / self.transition_forward_count,
        )

    def __stable_runtime(self, depth: int) -> _RecurrentIterationRuntime:
        active_transition_count = depth * self.transitions_per_iteration
        return _RecurrentIterationRuntime(
            settled_iterations=depth,
            active_iterations=depth,
            active_transition_count=active_transition_count,
            no_gradient_transition_count=(
                self.__no_gradient_transition_count(active_transition_count)
            ),
            complete=depth == self.maximum_iterations,
        )

    def __no_gradient_transition_count(self, active_transition_count: int) -> int:
        configured_no_gradient_count = self.__configured_no_gradient_transition_count
        if configured_no_gradient_count is not None:
            return configured_no_gradient_count
        gradient_transition_count = self.gradient_transition_count
        if gradient_transition_count is None:
            gradient_transition_count = self.__default_gradient_transition_count
        if gradient_transition_count is None:
            return 0
        return active_transition_count - gradient_transition_count

    def __current_runtime(self) -> _RecurrentIterationRuntime:
        return self.__runtime_for_progress(self.__current_progress())

    def __current_progress(self) -> int:
        return int(
            self.schedule.value(
                ForwardScheduleCounterOptions.FORWARD_CALL_PROGRESS
            ).item()
        )

    @property
    def maximum_tracked_updates(self) -> int:
        # A partial prefix cycle still ends in a tracked answer. Earlier
        # caps cannot expose more answers with a fixed prefix or suffix.
        prefix = self.__no_gradient_transition_count(self.maximum_transition_count)
        return self.maximum_iterations - prefix // self.transitions_per_iteration

    @property
    def active_iterations(self) -> int:
        return self.__current_runtime().active_iterations

    @property
    def stable_branch(self) -> RecurrentBranchExecutionPlan:
        return self.__current_runtime().branch_plan()

    @property
    def active_transition_count(self) -> int:
        return self.__current_runtime().active_transition_count

    @property
    def no_gradient_transition_count(self) -> int:
        return self.__current_runtime().no_gradient_transition_count

    @property
    def complete(self) -> bool:
        return self.__current_runtime().complete

    @property
    def transitioning(self) -> bool:
        return isinstance(self.__current_runtime(), _RecurrentSmoothHandoffRuntime)

    def record_successful_forward(self, count: int = 1) -> None:
        runtime = self.__current_runtime()
        if runtime.complete:
            return
        progress = min(
            self.__current_progress() + count,
            self.__saturation_progress,
        )
        self.schedule.set_value(
            ForwardScheduleCounterOptions.FORWARD_CALL_PROGRESS, progress
        )

    def snapshot(self) -> RecurrentIterationScheduleSnapshot:
        progress = self.__current_progress()
        runtime = self.__runtime_for_progress(progress)
        transitioning = isinstance(runtime, _RecurrentSmoothHandoffRuntime)
        if transitioning:
            transition_source_iterations = runtime.source_iterations
            transition_target_iterations = runtime.target_iterations
            transition_forward_index = runtime.transition_forward_index
            transition_weight = runtime.transition_weight
        else:
            transition_source_iterations = None
            transition_target_iterations = None
            transition_forward_index = None
            transition_weight = 0.0
        return RecurrentIterationScheduleSnapshot(
            iteration_unit=self.iteration_unit,
            initial_iterations=self.initial_iterations,
            maximum_iterations=self.maximum_iterations,
            active_iterations=runtime.active_iterations,
            maximum_transition_count=self.maximum_transition_count,
            active_transition_count=runtime.active_transition_count,
            gradient_transition_count=self.gradient_transition_count,
            no_gradient_transition_count=runtime.no_gradient_transition_count,
            iteration_increment=self.iteration_increment,
            forward_calls_before_iteration_increment=(
                self.forward_calls_before_iteration_increment
            ),
            forward_call_progress=progress,
            complete=runtime.complete,
            smooth_iteration_growth=self.smooth_iteration_growth,
            settled_iterations=runtime.settled_iterations,
            transitioning=transitioning,
            transition_source_iterations=transition_source_iterations,
            transition_target_iterations=transition_target_iterations,
            transition_forward_index=transition_forward_index,
            transition_forward_count=self.transition_forward_count,
            transition_weight=transition_weight,
        )

    def execution_plan(self) -> RecurrentIterationExecutionPlan:
        runtime = self.__current_runtime()
        target_branch = runtime.branch_plan()
        if not isinstance(runtime, _RecurrentSmoothHandoffRuntime):
            return RecurrentIterationExecutionPlan(target_branch=target_branch)

        source_transition_count = (
            runtime.source_iterations * self.transitions_per_iteration
        )
        source_branch = RecurrentBranchExecutionPlan(
            transition_count=source_transition_count,
            no_gradient_transition_count=self.__no_gradient_transition_count(
                source_transition_count
            ),
        )
        if self.__full_gradient_smooth_handoff:
            return RecurrentNestedSmoothHandoffExecutionPlan(
                source_branch=source_branch,
                target_branch=target_branch,
                transition_weight=runtime.transition_weight,
            )
        return RecurrentSmoothHandoffExecutionPlan(
            common_prefix_transition_count=source_branch.no_gradient_transition_count,
            source_branch=source_branch,
            target_branch=target_branch,
            transition_weight=runtime.transition_weight,
        )

    def __prepare_checkpoint(
        self,
        _module: nn.Module,
        state_dict: dict[str, Tensor],
        prefix: str,
        _local_metadata: dict[str, object],
        _strict: bool,
        _missing_keys: list[str],
        _unexpected_keys: list[str],
        _error_messages: list[str],
    ) -> None:
        checkpoint_key = f"{prefix}forward_call_progress"
        incoming_progress = state_dict.get(checkpoint_key)
        if incoming_progress is None:
            return
        progress = self.VALIDATOR.validate_checkpoint_progress(
            incoming_progress,
            checkpoint_key=checkpoint_key,
        )
        state_dict[checkpoint_key] = incoming_progress.new_tensor(
            min(progress, self.__saturation_progress)
        )
