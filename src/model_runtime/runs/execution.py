from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from lightning.pytorch.callbacks import Callback

from emperor.monitoring import MonitorOption, MonitorSettings
from model_runtime.packages import ModelPackage, RuntimeDefaultsError, dataset_name
from model_runtime.runs._handoff import (
    RunExperiment,
    TrainingExecutionRequest,
    TrainingRun,
    TrainingRunRequest,
    require_run_experiment,
)
from model_runtime.runs._outcomes import (
    RunRetryContext,
    TrainingOutcomeObserver,
    admit_run_plan_retry,
    new_execution_id,
    run_result,
    selected_retry,
)
from model_runtime.runs.artifacts import RunArtifacts
from model_runtime.runs.checkpoint_admission import (
    DEFAULT_CHECKPOINT_ADMISSION_POLICY,
    CheckpointAdmissionPolicy,
)
from model_runtime.runs.checkpoints import (
    CheckpointContinuation,
    CheckpointContinuationLifecycle,
    CheckpointExecution,
)
from model_runtime.runs.errors import (
    InvalidRunPlan,
    InvalidRunRequest,
    RunPlanExecutionError,
)
from model_runtime.runs.progress import RunProgress, require_run_progress
from model_runtime.runs.records import (
    PlanningBudget,
    RunPlan,
    RunPlanRetry,
    RunResult,
    RunSpec,
)


def _invalid_plan(message: str) -> InvalidRunPlan:
    return InvalidRunPlan(message)


def _require_model_package(value: object) -> ModelPackage:
    if not isinstance(value, ModelPackage):
        raise TypeError("Runs require a selected ModelPackage.")
    return value


def _selected_execution_budget(value: object) -> PlanningBudget:
    if value is None:
        return PlanningBudget()
    if not isinstance(value, PlanningBudget):
        raise TypeError("Run execution budget must be a PlanningBudget.")
    return value


def _selected_checkpoint_admission(
    value: object,
) -> CheckpointAdmissionPolicy:
    if not isinstance(value, CheckpointAdmissionPolicy):
        raise TypeError("Checkpoint admission must be a CheckpointAdmissionPolicy.")
    return value


@dataclass(frozen=True, slots=True)
class _ResolvedRunPlan:
    experiment_task: Any
    selected_presets: list[Any]
    canonical_task: str
    canonical_presets: set[str]
    canonical_datasets: set[str]


class _RunPlanValidator:
    __slots__ = ("budget", "package", "plan")

    def __init__(
        self,
        package: ModelPackage,
        plan: RunPlan,
        budget: PlanningBudget,
    ) -> None:
        self.package = package
        self.plan = plan
        self.budget = budget

    def validate(self) -> tuple[Any, list[Any], list[TrainingRunRequest]]:
        self._validate_plan_shape()
        resolved = self._resolve_plan()
        materialized = self._materialize_runs(resolved)
        return resolved.experiment_task, resolved.selected_presets, materialized

    def _validate_plan_shape(self) -> None:
        if self.plan.identity != self.package.identity:
            raise _invalid_plan(
                f"Run plan model '{self.plan.identity.catalog_key}' does not match "
                f"selected model '{self.package.catalog_key}'."
            )
        maximum_runs = self.budget.max_materialized_runs
        if maximum_runs is not None and len(self.plan.runs) > maximum_runs:
            raise _invalid_plan(
                f"Run plan contains {len(self.plan.runs)} Runs, exceeding the "
                f"execution maximum of {maximum_runs}."
            )
        if not self.plan.presets:
            raise _invalid_plan("Run plan requires at least one selected preset.")
        if not self.plan.datasets:
            raise _invalid_plan("Run plan requires at least one selected dataset.")
        if not self.plan.runs:
            raise _invalid_plan("Run plan requires at least one training run.")

    def _resolve_plan(self) -> _ResolvedRunPlan:
        try:
            experiment_task = self.package.resolve_experiment_task(
                self.plan.experiment_task
            )
            selected_presets = [
                self.package.resolve_preset(preset_name)
                for preset_name in self.plan.presets
            ]
            selected_datasets = [
                self.package.resolve_dataset(dataset, experiment_task)
                for dataset in self.plan.datasets
            ]
        except ValueError as exc:
            raise _invalid_plan(str(exc)) from exc
        canonical_task = self.package.task_name(experiment_task)
        canonical_presets = {
            self.package.preset_name(preset) for preset in selected_presets
        }
        canonical_datasets = {dataset_name(dataset) for dataset in selected_datasets}
        return _ResolvedRunPlan(
            experiment_task=experiment_task,
            selected_presets=selected_presets,
            canonical_task=canonical_task,
            canonical_presets=canonical_presets,
            canonical_datasets=canonical_datasets,
        )

    def _materialize_runs(
        self,
        resolved: _ResolvedRunPlan,
    ) -> list[TrainingRunRequest]:
        materialized: list[TrainingRunRequest] = []
        seen_ids: set[str] = set()
        for index, run in enumerate(self.plan.runs, start=1):
            self._validate_run_references(run, seen_ids, resolved)
            materialized.append(self._materialized_run(run, index, resolved))
        return materialized

    @staticmethod
    def _validate_run_references(
        run: RunSpec,
        seen_ids: set[str],
        resolved: _ResolvedRunPlan,
    ) -> None:
        if not run.id or run.id in seen_ids:
            detail = "empty" if not run.id else f"duplicate '{run.id}'"
            raise _invalid_plan(f"Run plan contains {detail} run id.")
        seen_ids.add(run.id)
        if run.experiment_task != resolved.canonical_task:
            raise _invalid_plan(
                f"Run '{run.id}' experiment task '{run.experiment_task}' does "
                f"not match plan task '{resolved.canonical_task}'."
            )
        if run.preset not in resolved.canonical_presets:
            raise _invalid_plan(f"Run plan contains unknown preset '{run.preset}'.")
        if run.dataset not in resolved.canonical_datasets:
            raise _invalid_plan(f"Run plan contains unknown dataset '{run.dataset}'.")
        if len(run.parameters) != len(run.overrides):
            raise _invalid_plan(
                f"Run '{run.id}' contains duplicate Runtime Defaults assignments."
            )

    def _materialized_run(
        self,
        run: RunSpec,
        index: int,
        resolved: _ResolvedRunPlan,
    ) -> TrainingRunRequest:
        try:
            runtime_defaults = self.package.runtime_defaults_spec
            parsed_overrides = runtime_defaults.parse_overrides(run.overrides)
            runtime_defaults.reject_conflicting_locked_overrides(
                run.preset,
                parsed_overrides,
            )
            preset = self.package.resolve_preset(run.preset)
            dataset = self.package.resolve_dataset(
                run.dataset,
                resolved.experiment_task,
            )
        except (RuntimeDefaultsError, InvalidRunRequest, ValueError) as exc:
            raise _invalid_plan(str(exc)) from exc
        return TrainingRunRequest(
            run_id=run.id,
            run_index=index,
            run_total=len(self.plan.runs),
            preset=preset,
            dataset_type=dataset,
            parameters=dict(run.overrides),
            config_overrides=dict(parsed_overrides),
        )


def _validated_materialized_runs(
    package: ModelPackage,
    plan: RunPlan,
    budget: PlanningBudget | None = None,
) -> tuple[Any, list[Any], list[TrainingRunRequest]]:
    selected_budget = _selected_execution_budget(budget)
    return _RunPlanValidator(package, plan, selected_budget).validate()


def _resolve_monitor_options(
    package: ModelPackage,
    monitor_names: Sequence[str],
) -> tuple[MonitorOption, ...]:
    if not monitor_names:
        return ()
    try:
        return tuple(package.resolve_monitors(list(monitor_names)))
    except ValueError as exc:
        raise _invalid_plan(str(exc)) from exc


def _monitor_callbacks(
    package: ModelPackage,
    monitor_options: Sequence[MonitorOption],
    run_overrides: Mapping[str, Any],
) -> list[Callback]:
    if not monitor_options:
        return []
    try:
        runtime_defaults = package.runtime_defaults_spec
        default_interval = (
            runtime_defaults.current_value("MONITOR_LOG_EVERY_N_STEPS")
            if "MONITOR_LOG_EVERY_N_STEPS" in runtime_defaults.supported_keys
            else 100
        )
        interval = int(
            run_overrides.get(
                "monitor_log_every_n_steps",
                default_interval,
            )
        )
        settings = MonitorSettings(log_every_n_steps=interval)
        return [option.build_callback(settings) for option in monitor_options]
    except (RuntimeDefaultsError, ValueError) as exc:
        raise _invalid_plan(str(exc)) from exc


@dataclass(frozen=True, slots=True)
class _RunExecutionOptions:
    artifacts: RunArtifacts
    progress: RunProgress | None
    progress_step_interval: int
    monitors: Sequence[str]
    continuation: CheckpointContinuation | None
    model_initializer: Callable[[object], None] | None
    budget: PlanningBudget | None
    checkpoint_admission: CheckpointAdmissionPolicy
    retry: RunPlanRetry | None


@dataclass(frozen=True, slots=True)
class _PreparedRunExecution:
    materialized_runs: tuple[_MaterializedTrainingRun, ...]
    callback_groups: tuple[list[Callback], ...]
    progress: RunProgress | None
    continuation: CheckpointExecution
    execution_id: str
    semantic_runs: Sequence[RunSpec]
    completed_results: Sequence[RunResult]


@dataclass(frozen=True, slots=True)
class _MaterializedTrainingRun:
    experiment: RunExperiment
    training_run: TrainingRun


def _pending_preset_groups(
    requests: Sequence[TrainingRunRequest],
) -> list[tuple[Any, list[tuple[int, TrainingRunRequest]]]]:
    groups: list[tuple[Any, list[tuple[int, TrainingRunRequest]]]] = []
    for position, request in enumerate(requests):
        for preset, entries in groups:
            if request.preset is preset:
                entries.append((position, request))
                break
        else:
            groups.append((request.preset, [(position, request)]))
    return groups


def _handoff_preset_name(package: ModelPackage, preset: object) -> str:
    try:
        return package.preset_name(preset)
    except (AttributeError, TypeError, ValueError):
        return type(preset).__name__


def _handoff_dataset_name(dataset_type: object) -> str:
    name = getattr(dataset_type, "__name__", None)
    return name if isinstance(name, str) else type(dataset_type).__name__


def _handoff_task_name(package: ModelPackage, experiment_task: object) -> str:
    try:
        return package.task_name(cast(Any, experiment_task))
    except (AttributeError, TypeError, ValueError):
        return type(experiment_task).__name__


def _validate_training_run_identity(
    package: ModelPackage,
    experiment_task: Any,
    position: int,
    request: TrainingRunRequest,
    training_run: TrainingRun,
) -> None:
    if training_run.run_id != request.run_id:
        raise _invalid_plan(
            f"Run materialization at position {position} expected run id "
            f"{request.run_id!r}, got {training_run.run_id!r}."
        )
    if training_run.run_index != request.run_index:
        raise _invalid_plan(
            f"Run materialization at position {position} expected run index "
            f"{request.run_index}, got {training_run.run_index}."
        )
    if training_run.run_total != request.run_total:
        raise _invalid_plan(
            f"Run materialization at position {position} expected run total "
            f"{request.run_total}, got {training_run.run_total}."
        )
    expected_preset_name = _handoff_preset_name(package, request.preset)
    actual_preset_name = _handoff_preset_name(package, training_run.preset)
    if (
        training_run.preset is not request.preset
        or actual_preset_name != expected_preset_name
    ):
        raise _invalid_plan(
            f"Run materialization at position {position} expected preset "
            f"'{expected_preset_name}', got '{actual_preset_name}'."
        )
    if training_run.dataset_type is not request.dataset_type:
        raise _invalid_plan(
            f"Run materialization at position {position} expected Dataset "
            f"'{_handoff_dataset_name(request.dataset_type)}', got "
            f"'{_handoff_dataset_name(training_run.dataset_type)}'."
        )
    if training_run.experiment_task is not experiment_task:
        raise _invalid_plan(
            f"Run materialization at position {position} expected Experiment "
            f"Task '{_handoff_task_name(package, experiment_task)}', got "
            f"'{_handoff_task_name(package, training_run.experiment_task)}'."
        )


def _validate_training_run_semantics(
    package: ModelPackage,
    position: int,
    request: TrainingRunRequest,
    training_run: TrainingRun,
) -> None:
    if training_run.parameters != request.parameters:
        raise _invalid_plan(
            f"Run materialization at position {position} did not preserve "
            "requested parameters."
        )
    if training_run.config_overrides != request.config_overrides:
        raise _invalid_plan(
            f"Run materialization at position {position} did not preserve "
            "Runtime Defaults overrides."
        )
    default_epochs = package.runtime_defaults_spec.current_value_or("NUM_EPOCHS", 10)
    expected_epochs = request.config_overrides.get("num_epochs", default_epochs)
    if training_run.num_epochs != expected_epochs:
        raise _invalid_plan(
            f"Run materialization at position {position} expected epoch count "
            f"{expected_epochs}, got {training_run.num_epochs}."
        )


def _validate_training_run_handoff(
    package: ModelPackage,
    experiment_task: Any,
    requests: Sequence[TrainingRunRequest],
    training_runs: Sequence[TrainingRun],
) -> None:
    for position, (request, training_run) in enumerate(
        zip(requests, training_runs, strict=True),
        start=1,
    ):
        if not isinstance(cast(object, training_run), TrainingRun):
            raise _invalid_plan(
                f"Run materialization at position {position} expected a "
                f"TrainingRun, got {type(training_run).__name__}."
            )
        _validate_training_run_identity(
            package,
            experiment_task,
            position,
            request,
            training_run,
        )
        _validate_training_run_semantics(package, position, request, training_run)


class _RunExecutor:
    __slots__ = ("options", "package_value", "plan")

    def __init__(
        self,
        package_value: object,
        plan: RunPlan,
        options: _RunExecutionOptions,
    ) -> None:
        self.package_value = package_value
        self.plan = plan
        self.options = options

    def execute(self) -> tuple[RunResult, ...]:
        package = _require_model_package(self.package_value)
        selected_budget = _selected_execution_budget(self.options.budget)
        selected_progress = (
            require_run_progress(self.options.progress)
            if self.options.progress is not None
            else None
        )
        experiment_task, _selected_presets, materialized_runs = (
            _validated_materialized_runs(package, self.plan, selected_budget)
        )
        monitor_options = _resolve_monitor_options(package, self.options.monitors)
        retry = self.options.retry
        if (
            self.options.model_initializer is not None
            and self.options.continuation is not None
        ):
            raise InvalidRunRequest(
                "Fresh model initialization cannot be combined with checkpoint continuation."
            )
        if retry is not None and self.options.continuation is not None:
            raise InvalidRunRequest(
                "Run Plan retry cannot be combined with checkpoint continuation."
            )
        retry_context = RunRetryContext(
            package,
            self.plan,
            materialized_runs,
            experiment_task,
            self.options.artifacts,
        )
        completed_results = admit_run_plan_retry(retry_context, retry)
        pending_offset = len(completed_results)
        if pending_offset == len(materialized_runs):
            return completed_results
        pending_requests = materialized_runs[pending_offset:]
        callback_groups = self._callback_groups(
            package,
            pending_requests,
            monitor_options,
        )
        with CheckpointContinuationLifecycle.admit(
            self.options.continuation,
            self.plan,
            admission_policy=self.options.checkpoint_admission,
        ) as continuation_lifecycle:
            scoped_runs = self._materialize_training_runs(
                package,
                experiment_task,
                pending_requests,
            )
            training_runs = [run.training_run for run in scoped_runs]
            continuation = continuation_lifecycle.bind_training_runs(training_runs)
            prepared = _PreparedRunExecution(
                materialized_runs=scoped_runs,
                callback_groups=callback_groups,
                progress=selected_progress,
                continuation=continuation,
                execution_id=(
                    retry.execution_id if retry is not None else new_execution_id()
                ),
                semantic_runs=self.plan.runs[pending_offset:],
                completed_results=completed_results,
            )
            return self._execute_training_runs(prepared)

    def _callback_groups(
        self,
        package: ModelPackage,
        materialized_runs: list[TrainingRunRequest],
        monitor_options: Sequence[MonitorOption],
    ) -> tuple[list[Callback], ...]:
        if monitor_options:
            return tuple(
                _monitor_callbacks(
                    package,
                    monitor_options,
                    materialized_run.config_overrides,
                )
                for materialized_run in materialized_runs
            )
        return tuple([] for _ in materialized_runs)

    def _materialize_training_runs(
        self,
        package: ModelPackage,
        experiment_task: Any,
        materialized_runs: list[TrainingRunRequest],
    ) -> tuple[_MaterializedTrainingRun, ...]:
        scoped_runs: list[tuple[int, _MaterializedTrainingRun]] = []
        for preset, entries in _pending_preset_groups(materialized_runs):
            scoped_runs.extend(
                self._materialize_preset_group(
                    package,
                    experiment_task,
                    preset,
                    entries,
                )
            )
        scoped_runs.sort(key=lambda item: item[0])
        ordered = tuple(run for _position, run in scoped_runs)
        training_runs = [run.training_run for run in ordered]
        _validate_training_run_handoff(
            package,
            experiment_task,
            materialized_runs,
            training_runs,
        )
        return ordered

    def _materialize_preset_group(
        self,
        package: ModelPackage,
        experiment_task: Any,
        preset: Any,
        entries: Sequence[tuple[int, TrainingRunRequest]],
    ) -> list[tuple[int, _MaterializedTrainingRun]]:
        experiment = require_run_experiment(
            package.build_experiment(
                preset,
                experiment_task=experiment_task,
                run_artifacts=self.options.artifacts,
            ),
            package.catalog_key,
        )
        requests = [request for _position, request in entries]
        training_runs = experiment.materialize_training_runs(requests)
        expected_count = len(requests)
        if len(training_runs) != expected_count:
            raise _invalid_plan(
                "Run plan materialization produced a different number of Runs: "
                f"expected {expected_count}, got {len(training_runs)}."
            )
        return [
            (position, _MaterializedTrainingRun(experiment, training_run))
            for (position, _request), training_run in zip(
                entries,
                training_runs,
                strict=True,
            )
        ]

    def _execute_training_runs(
        self,
        prepared: _PreparedRunExecution,
    ) -> tuple[RunResult, ...]:
        results = list(prepared.completed_results)
        for semantic_run, materialized_run, callbacks in zip(
            prepared.semantic_runs,
            prepared.materialized_runs,
            prepared.callback_groups,
            strict=True,
        ):
            training_run = materialized_run.training_run
            outcome = TrainingOutcomeObserver(prepared.execution_id)
            try:
                payload, log_dir = materialized_run.experiment.execute_training(
                    TrainingExecutionRequest(
                        training_run=training_run,
                        callbacks=callbacks,
                        progress=prepared.progress,
                        progress_step_interval=self.options.progress_step_interval,
                        ckpt_path=prepared.continuation.checkpoint_path,
                        model_validator=(
                            self.options.model_initializer
                            if self.options.model_initializer is not None
                            else prepared.continuation.strict_model_preloader
                        ),
                        resumed_from=prepared.continuation.provenance,
                        outcome_observer=outcome,
                    )
                )
            except Exception as exc:
                if outcome.committed_payload is not None:
                    assert outcome.committed_log_dir is not None
                    results.append(
                        run_result(
                            semantic_run,
                            outcome.committed_payload,
                            outcome.committed_log_dir,
                        )
                    )
                if results:
                    raise RunPlanExecutionError(
                        completed_results=results,
                        affected_run_id=semantic_run.id,
                        phase=outcome.phase,
                        execution_id=prepared.execution_id,
                    ) from exc
                raise
            results.append(run_result(semantic_run, payload, log_dir))
        return tuple(results)


def execute_runs(
    package: ModelPackage,
    plan: RunPlan,
    *,
    artifacts: RunArtifacts,
    progress: RunProgress | None = None,
    progress_step_interval: int = 1,
    monitors: Sequence[str] = (),
    continuation: CheckpointContinuation | None = None,
    model_initializer: Callable[[object], None] | None = None,
    budget: PlanningBudget | None = None,
    checkpoint_admission: CheckpointAdmissionPolicy = (
        DEFAULT_CHECKPOINT_ADMISSION_POLICY
    ),
    retry: RunPlanRetry | None = None,
) -> tuple[RunResult, ...]:
    options = _RunExecutionOptions(
        artifacts=artifacts,
        progress=progress,
        progress_step_interval=progress_step_interval,
        monitors=monitors,
        continuation=continuation,
        model_initializer=model_initializer,
        budget=budget,
        checkpoint_admission=_selected_checkpoint_admission(checkpoint_admission),
        retry=selected_retry(retry),
    )
    return _RunExecutor(package, plan, options).execute()


__all__ = ["execute_runs"]
