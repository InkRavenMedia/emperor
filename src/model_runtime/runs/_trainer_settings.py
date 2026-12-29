from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
from torch import nn

from emperor.experiments import ExperimentTask
from emperor.experiments.classifier import MixedImageClassifier
from emperor.neuron import NeuronCluster, NeuronClusterOptimizerSyncCallback
from model_runtime.packages import RuntimeDefaultsSpec
from model_runtime.packages.metric_direction import MetricDirection
from model_runtime.runs._terminal_checkpoint import (
    MixedImageBundleCheckpointCheck,
    MixedMacroCheckpoint,
    MixedMacroEarlyStopping,
    TrainEndModelCheckpoint,
)
from model_runtime.task_behavior import (
    experiment_task_behavior,
    image_classification_reconstruction_ranking_metric,
    predictive_bert_metric,
)


class TrainerSettings(TypedDict):
    trainer_args: dict[str, Any]
    callbacks: list[Callback]
    terminal_checkpoint_callback: NotRequired[ModelCheckpoint | None]


class RuntimeSettings(TypedDict):
    data_num_workers: int | None
    run_test_after_fit: bool
    seed: int | None


_MINIMIZED_METRICS = frozenset(
    {
        "loss",
        "loss_epoch",
        "auxiliary_loss",
        "byte_reconstruction_loss",
        "nll",
        "perplexity",
        "cross_entropy",
        "symbol_cross_entropy",
        "bits_per_byte",
    }
)


def metric_mode(metric: str, explicit: object) -> Literal["min", "max"]:
    if explicit == MetricDirection.MIN:
        return "min"
    if explicit == MetricDirection.MAX:
        return "max"
    if explicit is not None:
        raise ValueError("CALLBACK_EARLY_STOPPING_MODE must be min, max, or None.")
    if metric.rsplit("/", 1)[-1] in _MINIMIZED_METRICS or "loss" in metric:
        return "min"
    return "max"


def trainer_arguments(
    runtime_defaults: RuntimeDefaultsSpec, config_overrides: dict[str, Any]
) -> dict[str, Any]:
    trainer_args: dict[str, Any] = {}
    for key, value in runtime_defaults.items_with_prefix("TRAINER_"):
        if value is None:
            continue
        clean_key = key[len("TRAINER_") :].lower()
        trainer_args[clean_key] = config_overrides.get(key.lower(), value)

    for key, value in config_overrides.items():
        if not key.startswith("trainer_"):
            continue
        clean_key = key[len("trainer_") :]
        if value is not None:
            trainer_args[clean_key] = value
    return trainer_args


def extend_fit_callbacks(
    callbacks: list[Callback],
    model: object,
    task: ExperimentTask,
    *,
    resuming: bool,
) -> None:
    if (
        isinstance(model, nn.Module)
        and not any(
            isinstance(callback, NeuronClusterOptimizerSyncCallback)
            for callback in callbacks
        )
        and any(isinstance(module, NeuronCluster) for module in model.modules())
    ):
        callbacks.append(NeuronClusterOptimizerSyncCallback())
    if resuming and task in (
        ExperimentTask.MIXED_IMAGE_CLASSIFICATION,
        ExperimentTask.MASKED_IMAGE_PRETRAINING,
    ):
        callbacks.append(MixedImageBundleCheckpointCheck())


class TrainerCallbackSettings:
    """Resolve checkpoint and early-stopping callbacks from one monitoring policy."""

    experiment_task: ExperimentTask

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
        if (
            self.experiment_task is ExperimentTask.BERT_PRETRAINING
            and self._trainer_config_value(
                runtime_defaults, config_overrides, "CONTINUATION_LENGTH", 0
            )
            and "callback_early_stopping_metric" not in config_overrides
        ):
            return predictive_bert_metric(
                self._trainer_config_value(
                    runtime_defaults, config_overrides, "MASKED_WORD_WEIGHT", 0.5
                ),
                self._trainer_config_value(
                    runtime_defaults, config_overrides, "CONTEXT_MASK_PROBABILITY", 0.15
                ),
            ), "max"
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
