from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from itertools import chain
from typing import cast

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

    def starts_gradient_suffix(self, transition_index: int) -> bool:
        has_no_gradient_prefix = self.no_gradient_transition_count > 0
        is_first_gradient_step = transition_index == self.no_gradient_transition_count
        return has_no_gradient_prefix and is_first_gradient_step

    def gradient_context(self, transition_index: int) -> AbstractContextManager[None]:
        if self.tracks_gradients(transition_index):
            return nullcontext()
        return torch.no_grad()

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


@dataclass(frozen=True)
class _IterationBounds:
    """Static depth and gradient policy shared by execution and configuration checks."""

    iteration_unit: str
    maximum_iterations: int
    transitions_per_iteration: int
    initial_iterations: int
    iteration_increment: int
    prefix: int | None
    suffix: int | None

    def untracked(self, active_transition_count: int) -> int:
        if self.prefix is not None:
            return self.prefix
        if self.suffix is None:
            return 0
        return active_transition_count - self.suffix

    @property
    def maximum_tracked_updates(self) -> int:
        # A partial prefix cycle still ends in a tracked answer.
        prefix = self.untracked(
            self.maximum_iterations * self.transitions_per_iteration
        )
        return self.maximum_iterations - prefix // self.transitions_per_iteration

    def tracked_answer_windows(self) -> Iterator[range]:
        """One-based differentiable answer indices across reachable forward depths."""
        growth = range(
            self.initial_iterations, self.maximum_iterations, self.iteration_increment
        )
        for depth in chain(growth, (self.maximum_iterations,)):
            prefix = self.untracked(depth * self.transitions_per_iteration)
            yield range(1 + prefix // self.transitions_per_iteration, depth + 1)


class RecurrentIterationSchedule(nn.Module):
    VALIDATOR = RecurrentIterationScheduleValidator

    @classmethod
    def describe(cls, config: RecurrentCompositionConfig) -> _IterationBounds:
        """Resolve answer units and gradient defaults without allocating a schedule."""
        cls.VALIDATOR.validate_config(config)
        if isinstance(config, RecurrentLayerConfig):
            unit, maximum, transitions = "transition", config.max_steps, 1
            default_suffix = None
        elif isinstance(config, TinyRecursiveModelRecurrentConfig):
            unit, maximum = "answer_cycle", config.answer_update_count
            transitions = cast(int, config.latent_updates_per_answer_update) + 1
            default_suffix = transitions
        else:
            hierarchical = cast(HierarchicalReasoningModelRecurrentConfig, config)
            unit, maximum = "high_cycle", hierarchical.high_cycles
            transitions = cast(int, hierarchical.low_cycles) + 1
            default_suffix = 2
        cls.VALIDATOR.validate_iteration_controls(
            config, cast(int, maximum), transitions
        )
        suffix = config.gradient_transition_count
        return _IterationBounds(
            unit,
            cast(int, maximum),
            transitions,
            cast(int, config.initial_iterations),
            cast(int, config.iteration_increment),
            config.no_gradient_transition_count,
            default_suffix if suffix is None else suffix,
        )

    def __init__(self, config: RecurrentCompositionConfig) -> None:
        super().__init__()
        self.cfg = config
        self.bounds = self.describe(config)
        self.iteration_unit = self.bounds.iteration_unit
        self.maximum_iterations = self.bounds.maximum_iterations
        self.transitions_per_iteration = self.bounds.transitions_per_iteration
        self.maximum_transition_count = (
            self.maximum_iterations * self.transitions_per_iteration
        )
        self.initial_iterations = self.bounds.initial_iterations
        self.gradient_transition_count = self.cfg.gradient_transition_count
        self.iteration_increment = self.bounds.iteration_increment
        self.forward_calls_before_iteration_increment: int = (
            self.cfg.forward_calls_before_iteration_increment
        )
        self.smooth_iteration_growth = self.cfg.smooth_iteration_growth_flag is True
        self.transition_forward_count = (
            self.forward_calls_before_iteration_increment // 2
            if self.smooth_iteration_growth
            else 0
        )
        self.__full_gradient_smooth_handoff = (
            self.smooth_iteration_growth
            and self.bounds.prefix == 0
            and self.gradient_transition_count is None
        )
        self.__saturation_progress = self.__compute_saturation_progress()

        self.register_buffer(
            "forward_call_progress",
            torch.zeros((), dtype=torch.long),
            persistent=True,
        )
        preparation = self.register_load_state_dict_pre_hook(self.__prepare_checkpoint)
        self.checkpoint_preparation_id = preparation.id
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
                self.bounds.untracked(active_transition_count)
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
                self.bounds.untracked(active_transition_count)
            ),
            complete=depth == self.maximum_iterations,
        )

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
        return self.bounds.maximum_tracked_updates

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
            no_gradient_transition_count=self.bounds.untracked(source_transition_count),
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
        self.prepare_checkpoint_state(cast(dict[str, object], state_dict), prefix)

    def prepare_checkpoint_state(
        self, state_dict: dict[str, object], prefix: str
    ) -> None:
        """Check schedule progress before installation and clamp it for loading."""
        checkpoint_key = f"{prefix}forward_call_progress"
        incoming_progress = state_dict.get(checkpoint_key)
        if incoming_progress is None:
            return
        self.VALIDATOR.validate_checkpoint_progress_tensor(
            incoming_progress, checkpoint_key
        )
        incoming_progress = cast(Tensor, incoming_progress)
        progress = int(incoming_progress.item())
        self.VALIDATOR.validate_checkpoint_progress(
            progress, checkpoint_key=checkpoint_key
        )
        state_dict[checkpoint_key] = incoming_progress.new_tensor(
            min(progress, self.__saturation_progress)
        )
