from __future__ import annotations

import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from emperor.config import BaseOptions
from emperor.experiments import (
    ExperimentTask,
    ImageClassificationReconstructionObjective,
    experiment_task_name,
)
from emperor.experiments.classifier import MixedImageClassifier
from model_runtime.packages import ModelPackage, RuntimeDefaultsSpec
from model_runtime.runs._handoff import (
    TrainingExecutionRequest,
    TrainingRun,
    TrainingRunRequest,
)
from model_runtime.runs._lightning_progress import lightning_progress_adapter
from model_runtime.runs._outcomes import TrainingOutcomeObserver
from model_runtime.runs._progress_events import (
    DatasetCompletedEvent,
    DatasetStartedEvent,
    RunProgressEvent,
    TrainingErrorEvent,
)
from model_runtime.runs._terminal_checkpoint import (
    MixedMacroCheckpoint,
    MixedMacroEarlyStopping,
    TrainEndModelCheckpoint,
    save_terminal_last_checkpoint,
)
from model_runtime.runs._trainer_settings import (
    RuntimeSettings,
    TrainerSettings,
    extend_fit_callbacks,
    metric_mode,
    trainer_arguments,
)
from model_runtime.runs.artifacts import FilesystemRunArtifacts, RunArtifacts
from model_runtime.runs.progress import (
    ContextualRunProgress,
    RunProgress,
    RunProgressContext,
    contextual_run_progress,
)
from model_runtime.task_behavior import (
    bert_validation_metric,
    experiment_task_behavior,
    image_classification_reconstruction_ranking_metric,
)


@dataclass(frozen=True, slots=True)
class _TrainingRuntime:
    trainer_config: TrainerSettings
    runtime_config: RuntimeSettings
    dataset: Any
    model: Any
    terminal_checkpoint_callback: ModelCheckpoint | None


@dataclass(frozen=True, slots=True)
class _StartedTrainingRun:
    logger: Any
    progress_callbacks: list[Callback]


@dataclass(slots=True)
class _TrainingExecutionState:
    training_run: TrainingRun
    options: TrainingExecutionRequest
    run_progress: ContextualRunProgress | None
    outcome: TrainingOutcomeObserver
    fit_metrics: dict[str, Any] = field(default_factory=dict[str, Any])


def _result_parameters(training_run: TrainingRun) -> dict[str, object]:
    parameters = dict(training_run.parameters)
    if (
        training_run.experiment_task
        is ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION
    ):
        config: Any = training_run.config
        parameters["objective"] = config.objective.name
        if config.classifier_head_config is not None:
            parameters["classifier_head_option"] = config.classifier_head_option.name
            if config.classifier_head_bank_size is not None:
                parameters["classifier_head_bank_size"] = (
                    config.classifier_head_bank_size
                )
        if config.reconstruction_head_config is not None:
            parameters["reconstruction_head_option"] = (
                config.reconstruction_head_option.name
            )
            parameters["mask_ratio"] = config.mask_ratio
            parameters["mask_block_size"] = config.mask_block_size
            if config.reconstruction_head_bank_size is not None:
                parameters["reconstruction_head_bank_size"] = (
                    config.reconstruction_head_bank_size
                )
        if config.objective is ImageClassificationReconstructionObjective.BOTH:
            parameters["reconstruction_loss_weight"] = config.reconstruction_loss_weight
    return parameters


class ExperimentBase:
    def __init__(
        self,
        preset: BaseOptions | None = None,
        experiment_task: ExperimentTask | str | None = None,
        *,
        model_package: ModelPackage,
        run_artifacts: RunArtifacts | None = None,
    ) -> None:
        if not isinstance(cast(object, model_package), ModelPackage):
            raise TypeError("Runs require an explicit ModelPackage.")
        self.model_package = model_package
        self.run_artifacts = (
            run_artifacts if run_artifacts is not None else FilesystemRunArtifacts()
        )
        self.preset = preset
        self.experiment_task = model_package.resolve_experiment_task(experiment_task)
        self.dataset_options = model_package.dataset_options_for_task(
            self.experiment_task
        )
        runtime_defaults = model_package.runtime_defaults_spec
        default_epochs = runtime_defaults.current_value_or("NUM_EPOCHS", 10)
        self.num_epochs = cast(int, default_epochs)
        self.preset_generator = model_package.presets
        self.preset_enum = model_package.preset_type

    def _load_trainer_config(
        self,
        config_overrides: dict[str, Any] | None = None,
    ) -> TrainerSettings:
        runtime_defaults = self.model_package.runtime_defaults_spec
        config_overrides = config_overrides or {}
        if self.experiment_task.uses_image_bundle:
            # Bundle fits and masked pretraining save full checkpoints by default.
            checkpoint_enabled = config_overrides.get(
                "trainer_enable_checkpointing",
                config_overrides.get("callback_checkpoint_flag", True),
            )
            config_overrides = {
                "trainer_enable_checkpointing": checkpoint_enabled,
                "callback_checkpoint_flag": checkpoint_enabled,
                **config_overrides,
            }
        trainer_args = self._trainer_args(runtime_defaults, config_overrides)
        if (
            self.experiment_task is ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION
            and trainer_args.get("accumulate_grad_batches", 1) != 1
        ):
            raise ValueError(
                "Image classification and reconstruction requires "
                "trainer_accumulate_grad_batches=1."
            )
        checkpoint = self._checkpoint_callback(runtime_defaults, config_overrides)
        return {
            "trainer_args": trainer_args,
            "callbacks": self._trainer_callbacks(
                runtime_defaults,
                config_overrides,
                checkpoint,
            ),
            "terminal_checkpoint_callback": (
                None if isinstance(checkpoint, TrainEndModelCheckpoint) else checkpoint
            ),
        }

    def _trainer_callbacks(
        self,
        runtime_defaults: RuntimeDefaultsSpec,
        config_overrides: dict[str, Any],
        checkpoint: ModelCheckpoint | None,
    ) -> list[Callback]:
        callbacks: list[Callback] = []
        early_stopping = self._early_stopping_callback(
            runtime_defaults,
            config_overrides,
        )
        if early_stopping is not None:
            callbacks.append(early_stopping)
        if checkpoint is not None:
            callbacks.append(checkpoint)

        for _key, value in runtime_defaults.items_with_prefix("CALLBACK_"):
            if isinstance(value, Callback):
                callbacks.append(value)
        return callbacks

    def _early_stopping_callback(
        self,
        runtime_defaults: RuntimeDefaultsSpec,
        config_overrides: dict[str, Any],
    ) -> EarlyStopping | None:
        early_stopping_patience = self._trainer_config_value(
            runtime_defaults,
            config_overrides,
            "CALLBACK_EARLY_STOPPING_PATIENCE",
            0,
        )
        if early_stopping_patience <= 0:
            return None
        metric, mode = self._monitor_policy(runtime_defaults, config_overrides)
        mixed_macro = self._monitors_mixed_macro(metric)
        callback_type = MixedMacroEarlyStopping if mixed_macro else EarlyStopping
        return callback_type(
            monitor=metric,
            patience=early_stopping_patience,
            min_delta=self._trainer_config_value(
                runtime_defaults,
                config_overrides,
                "CALLBACK_EARLY_STOPPING_MIN_DELTA",
                0.0,
            ),
            strict=self._trainer_config_value(
                runtime_defaults,
                config_overrides,
                "CALLBACK_EARLY_STOPPING_STRICT",
                True,
            ),
            check_finite=self._trainer_config_value(
                runtime_defaults,
                config_overrides,
                "CALLBACK_EARLY_STOPPING_CHECK_FINITE",
                True,
            ),
            mode=mode,
            check_on_train_epoch_end=False if mixed_macro else None,
        )

    def _checkpoint_callback(
        self,
        runtime_defaults: RuntimeDefaultsSpec,
        config_overrides: dict[str, Any],
    ) -> ModelCheckpoint | None:
        checkpoint_flag = self._trainer_config_value(
            runtime_defaults,
            config_overrides,
            "CALLBACK_CHECKPOINT_FLAG",
            False,
        )
        if not checkpoint_flag:
            return None
        metric, mode = self._monitor_policy(runtime_defaults, config_overrides)
        checkpoint_type = (
            TrainEndModelCheckpoint
            if self.experiment_task.uses_image_bundle
            else ModelCheckpoint
        )
        mixed_macro = self._monitors_mixed_macro(metric)
        if mixed_macro:
            checkpoint_type = MixedMacroCheckpoint
        return checkpoint_type(
            monitor=metric,
            save_top_k=1,
            save_last=True,
            mode=mode,
            save_on_train_epoch_end=False if mixed_macro else None,
        )

    def _monitors_mixed_macro(self, metric: str) -> bool:
        return (
            self.experiment_task is ExperimentTask.MIXED_IMAGE_CLASSIFICATION
            and metric in MixedImageClassifier.validation_macro_metrics
        )

    def _monitor_policy(
        self,
        runtime_defaults: RuntimeDefaultsSpec,
        config_overrides: dict[str, Any],
    ) -> tuple[str, Literal["min", "max"]]:
        if self.experiment_task is ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION:
            objective = config_overrides.get(
                "objective", runtime_defaults.current_value("OBJECTIVE")
            )
            ranking = image_classification_reconstruction_ranking_metric(objective)
            return ranking.key, "min" if ranking.direction < 0 else "max"
        if self.experiment_task is ExperimentTask.MASKED_IMAGE_PRETRAINING:
            config_overrides = {
                "callback_early_stopping_metric": experiment_task_behavior(
                    self.experiment_task
                )
                .ranking_metrics[0]
                .key,
                **config_overrides,
            }
        metric = self._trainer_config_value(
            runtime_defaults,
            config_overrides,
            "CALLBACK_EARLY_STOPPING_METRIC",
            "validation/loss",
        )
        mode = self._trainer_config_value(
            runtime_defaults,
            config_overrides,
            "CALLBACK_EARLY_STOPPING_MODE",
        )
        return metric, metric_mode(metric, mode)

    def _trainer_config_value(
        self,
        runtime_defaults: RuntimeDefaultsSpec,
        config_overrides: dict[str, Any],
        key: str,
        default: Any = None,
    ) -> Any:
        return config_overrides.get(
            key.lower(),
            runtime_defaults.current_value_or(key, default),
        )

    def _load_runtime_config(
        self,
        config_overrides: dict[str, Any] | None = None,
    ) -> RuntimeSettings:
        runtime_defaults = self.model_package.runtime_defaults_spec
        config_overrides = config_overrides or {}

        def runtime_value(key: str, default: Any) -> Any:
            return self._trainer_config_value(
                runtime_defaults, config_overrides, key, default
            )

        return {
            "data_num_workers": runtime_value("DATA_NUM_WORKERS", None),
            "run_test_after_fit": runtime_value("RUN_TEST_AFTER_FIT", True),
            "seed": runtime_value("SEED", None),
        }

    def _configure_dataset(
        self,
        dataset: Any,
        runtime_config: RuntimeSettings,
    ) -> None:
        data_num_workers = runtime_config.get("data_num_workers")
        if data_num_workers is not None and hasattr(dataset, "num_workers"):
            dataset.num_workers = int(data_num_workers)
        seed = runtime_config.get("seed")
        if seed is not None and hasattr(dataset, "seed"):
            dataset.seed = int(seed)

    def _dataset_constructor_kwargs(
        self,
        training_run: TrainingRun,
    ) -> dict[str, Any]:
        """Return Experiment Task arguments for a data module."""

        return experiment_task_behavior(
            training_run.experiment_task
        ).dataset_constructor_kwargs(training_run.config)

    def _build_dataset(self, training_run: TrainingRun) -> Any:
        experiment_task_behavior(training_run.experiment_task).validate_dataset(
            training_run.dataset_type, training_run.config
        )
        return training_run.dataset_type(
            **self._dataset_constructor_kwargs(training_run)
        )

    def _trainer_args(
        self,
        runtime_defaults: RuntimeDefaultsSpec,
        config_overrides: dict[str, Any],
    ) -> dict[str, Any]:
        return trainer_arguments(runtime_defaults, config_overrides)

    def materialize_training_runs(
        self,
        materialized_runs: Sequence[TrainingRunRequest],
    ) -> list[TrainingRun]:
        """Materialize an accepted semantic Run Plan for execution."""
        untrusted_runs = cast(Sequence[object], materialized_runs)
        if any(not isinstance(run, TrainingRunRequest) for run in untrusted_runs):
            raise TypeError(
                "Run Experiment materialization requires TrainingRunRequest values."
            )
        training_runs: list[TrainingRun] = []
        for run in materialized_runs:
            preset = cast(BaseOptions, run.preset)
            dataset_type = run.dataset_type
            run_overrides = dict(run.config_overrides)
            run_parameters = run.parameters
            run_epochs = cast(
                int,
                run_overrides.get("num_epochs", self.num_epochs),
            )
            configuration = self.model_package.build_configuration(
                preset,
                dataset_type,
                experiment_task=self.experiment_task,
                config_overrides=run_overrides,
            )
            experiment_task_behavior(self.experiment_task).validate_configuration(
                configuration
            )
            training_runs.append(
                TrainingRun(
                    experiment_task=self.experiment_task,
                    preset=preset,
                    dataset_type=dataset_type,
                    config=configuration,
                    config_overrides=run_overrides,
                    num_epochs=run_epochs,
                    parameters=dict(run_parameters),
                    run_id=run.run_id,
                    run_index=run.run_index,
                    run_total=run.run_total,
                )
            )
        return training_runs

    def execute_training_run(
        self,
        training_run: TrainingRun,
        *,
        callbacks: Sequence[Callback],
        progress: RunProgress | None = None,
        progress_step_interval: int = 1,
        ckpt_path: Path | None = None,
        model_validator: Callable[[object], None] | None = None,
        resumed_from: Mapping[str, object] | None = None,
    ) -> tuple[dict[str, Any], str]:
        """Execute one materialized Run through the public runtime Interface."""

        request = TrainingExecutionRequest(
            training_run=training_run,
            callbacks=callbacks,
            progress=progress,
            progress_step_interval=progress_step_interval,
            ckpt_path=ckpt_path,
            model_validator=model_validator,
            resumed_from=resumed_from,
        )
        return self.execute_training(request)

    def execute_training(
        self,
        request: TrainingExecutionRequest,
    ) -> tuple[dict[str, Any], str]:
        if not isinstance(cast(object, request), TrainingExecutionRequest):
            raise TypeError(
                "Run Experiment execution requires a TrainingExecutionRequest."
            )
        run_progress = contextual_run_progress(
            request.progress,
            self._run_progress_context(request.training_run),
        )
        state = _TrainingExecutionState(
            request.training_run,
            request,
            run_progress,
            request.outcome_observer or TrainingOutcomeObserver(),
        )
        try:
            runtime = self._prepare_training_runtime(state)
            started = self._start_training_execution(state)
            trainer = self._build_training_trainer(state, runtime, started)
            self._fit_and_test_training(state, trainer, runtime)
            return self._complete_training_execution(state, trainer, started)
        except Exception as exc:
            if not state.outcome.is_committed:
                self._emit_training_error_preserving_primary(exc, state.run_progress)
            raise

    def _prepare_training_runtime(
        self,
        state: _TrainingExecutionState,
    ) -> _TrainingRuntime:
        overrides = state.training_run.config_overrides
        if self.experiment_task is ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION:
            configuration: Any = state.training_run.config
            overrides = {**overrides, "objective": configuration.objective}
        trainer_config = self._load_trainer_config(overrides)
        runtime_config = self._load_runtime_config(state.training_run.config_overrides)
        if runtime_config["seed"] is not None:
            seed_everything(int(runtime_config["seed"]), workers=True)
        dataset = self._build_dataset(state.training_run)
        self._configure_dataset(dataset, runtime_config)
        model = self.model_package.build_model(state.training_run.config)
        if state.options.model_validator is not None:
            state.options.model_validator(model)
        return _TrainingRuntime(
            trainer_config=trainer_config,
            runtime_config=runtime_config,
            dataset=dataset,
            model=model,
            terminal_checkpoint_callback=trainer_config.get(
                "terminal_checkpoint_callback"
            ),
        )

    def _start_training_execution(
        self,
        state: _TrainingExecutionState,
    ) -> _StartedTrainingRun:
        parameters = _result_parameters(state.training_run)
        if isinstance(self.run_artifacts, FilesystemRunArtifacts):
            reservation = self.run_artifacts.reserve_run(
                self.model_package.identity,
                state.training_run.preset.name,
                state.training_run.dataset_type.__name__,
                parameters,
            )
            logger = TensorBoardLogger(
                save_dir=str(self.run_artifacts.root),
                name=reservation.name,
                version=reservation.version,
            )
            if Path(logger.log_dir).resolve() != reservation.log_dir:
                raise RuntimeError(
                    "Logger did not consume its reserved Run Artifact directory."
                )
        else:
            logger = TensorBoardLogger(
                save_dir=str(self.run_artifacts.root),
                name=self.run_artifacts.run_name(
                    self.model_package.identity,
                    state.training_run.preset.name,
                    state.training_run.dataset_type.__name__,
                    parameters,
                ),
            )
        if state.run_progress is not None:
            state.run_progress = state.run_progress.with_log_dir(logger.log_dir)
        self._emit_dataset_started(
            state.training_run,
            state.run_progress,
            resumed_from=state.options.resumed_from,
        )
        progress_callbacks = (
            [
                lightning_progress_adapter(
                    state.run_progress,
                    step_interval=state.options.progress_step_interval,
                )
            ]
            if state.run_progress is not None
            else []
        )
        return _StartedTrainingRun(logger, progress_callbacks)

    def _build_training_trainer(
        self,
        state: _TrainingExecutionState,
        runtime: _TrainingRuntime,
        started: _StartedTrainingRun,
    ) -> Trainer:
        task = state.training_run.experiment_task
        resuming = state.options.ckpt_path is not None
        trainer_args: dict[str, Any] = dict(runtime.trainer_config["trainer_args"])
        if (
            task.uses_image_bundle
            and isinstance(trainer_args.get("devices"), int)
            and trainer_args["devices"] != 1
        ):
            # Spawn inside fit/test so each worker operates on the same reserved run.
            trainer_args["strategy"] = "ddp_spawn_find_unused_parameters_true"
        callbacks = [
            *runtime.trainer_config["callbacks"],
            *state.options.callbacks,
            *started.progress_callbacks,
        ]
        extend_fit_callbacks(callbacks, runtime.model, task, resuming=resuming)
        return Trainer(
            max_epochs=state.training_run.num_epochs,
            logger=started.logger,
            callbacks=callbacks,
            **trainer_args,
        )

    @staticmethod
    def _fit_and_test_training(
        state: _TrainingExecutionState,
        trainer: Trainer,
        runtime: _TrainingRuntime,
    ) -> None:
        if state.options.ckpt_path is None:
            trainer.fit(runtime.model, datamodule=runtime.dataset)
        else:
            trainer.fit(
                runtime.model,
                datamodule=runtime.dataset,
                ckpt_path=state.options.ckpt_path,
                weights_only=True,
            )
        if runtime.terminal_checkpoint_callback is not None:
            save_terminal_last_checkpoint(trainer, runtime.terminal_checkpoint_callback)
        if runtime.runtime_config["run_test_after_fit"] and getattr(
            runtime.dataset, "supports_test", True
        ):
            if state.training_run.experiment_task.uses_image_bundle:
                # Lightning clears validation scores when it starts the test loop.
                state.fit_metrics = dict(trainer.callback_metrics)
            trainer.test(runtime.model, datamodule=runtime.dataset)

    def _complete_training_execution(
        self,
        state: _TrainingExecutionState,
        trainer: Trainer,
        started: _StartedTrainingRun,
    ) -> tuple[dict[str, Any], str]:
        state.outcome.begin_result_commit()
        result = self._training_result(
            state.training_run,
            trainer,
            resumed_from=state.options.resumed_from,
        )
        if state.fit_metrics:
            metrics = {**state.fit_metrics, **trainer.callback_metrics}
            result.update(self.run_artifacts.result_metrics_payload(metrics))
        result.update(state.outcome.receipt_fields(state.training_run.run_id))
        log_dir = started.logger.log_dir
        committed_result = state.outcome.prepare_commit(result)
        self.run_artifacts.write_result(log_dir, result)
        state.outcome.commit(committed_result, log_dir)
        state.outcome.project(
            lambda: self.run_artifacts.update_best_results(
                self.model_package.identity,
                state.training_run.experiment_task,
                result,
            ),
            lambda: self._emit_dataset_completed(
                result,
                state.run_progress,
                resumed_from=state.options.resumed_from,
            ),
        )
        return result, log_dir

    def _run_progress_context(
        self,
        training_run: TrainingRun,
    ) -> RunProgressContext:
        return RunProgressContext(
            experiment_task=experiment_task_name(training_run.experiment_task),
            dataset=training_run.dataset_type.__name__,
            preset=self.model_package.preset_name(training_run.preset),
            preset_key=training_run.preset.name,
            log_dir=None,
            run_id=training_run.run_id,
            run_index=training_run.run_index,
            run_total=training_run.run_total,
            total_epochs=training_run.num_epochs,
        )

    def _emit_dataset_started(
        self,
        training_run: TrainingRun,
        progress: ContextualRunProgress | None,
        *,
        resumed_from: Mapping[str, object] | None = None,
    ) -> None:
        self._write_progress_event(
            progress,
            DatasetStartedEvent(
                params=training_run.parameters,
                resumed_from=resumed_from,
            ),
        )

    def _emit_training_error(
        self,
        exc: Exception,
        progress: ContextualRunProgress | None,
    ) -> None:
        self._write_progress_event(
            progress,
            TrainingErrorEvent(
                error=str(exc),
                traceback=traceback.format_exc(),
            ),
        )

    def _emit_training_error_preserving_primary(
        self,
        exc: Exception,
        progress: ContextualRunProgress | None,
    ) -> None:
        try:
            self._emit_training_error(exc, progress)
        except Exception as progress_exc:
            exc.add_note(
                "Failed to persist the training error progress event: "
                f"{type(progress_exc).__name__}: {progress_exc}"
            )

    def _emit_dataset_completed(
        self,
        result: dict[str, Any],
        progress: ContextualRunProgress | None,
        *,
        resumed_from: Mapping[str, object] | None = None,
    ) -> None:
        self._write_progress_event(
            progress,
            DatasetCompletedEvent(
                metrics=result["metrics"],
                resumed_from=resumed_from,
            ),
        )

    @staticmethod
    def _write_progress_event(
        progress: ContextualRunProgress | None,
        event: RunProgressEvent,
    ) -> None:
        if progress is not None:
            progress.write_event(event)

    def _training_result(
        self,
        training_run: TrainingRun,
        trainer: Trainer,
        *,
        resumed_from: Mapping[str, object] | None = None,
    ) -> dict[str, Any]:
        result = {
            **self.model_package.identity.to_payload(),
            "experimentTask": experiment_task_name(training_run.experiment_task),
            "dataset": training_run.dataset_type.__name__,
            "preset": self.model_package.preset_name(training_run.preset),
            "presetKey": training_run.preset.name,
            "params": _result_parameters(training_run),
            **self.run_artifacts.result_metrics_payload(trainer.callback_metrics),
            **({"resumedFrom": dict(resumed_from)} if resumed_from is not None else {}),
        }
        if training_run.experiment_task is ExperimentTask.BERT_PRETRAINING:
            result["rankingMetric"] = bert_validation_metric(training_run.dataset_type)
        elif training_run.experiment_task is ExperimentTask.MASKED_IMAGE_PRETRAINING:
            result["rankingMetric"] = (
                experiment_task_behavior(training_run.experiment_task)
                .ranking_metrics[0]
                .key
            )
        elif (
            training_run.experiment_task
            is ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION
        ):
            configuration: Any = training_run.config
            objective = configuration.objective
            result["objective"] = objective.value
            result["classVocabulary"] = configuration.class_vocabulary
            result["sourceNames"] = list(configuration.source_names)
            result["rankingMetric"] = (
                image_classification_reconstruction_ranking_metric(objective).key
            )
        return result


__all__ = ["ExperimentBase"]
