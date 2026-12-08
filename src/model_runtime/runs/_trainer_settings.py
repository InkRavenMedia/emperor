"""Trainer and runtime setup records and Lightning option translation."""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from torch import nn

from emperor.experiments import ExperimentTask
from emperor.neuron import NeuronCluster, NeuronClusterOptimizerSyncCallback
from model_runtime.packages import RuntimeDefaultsSpec
from model_runtime.packages.metric_direction import MetricDirection
from model_runtime.runs._terminal_checkpoint import MixedImageBundleCheckpointCheck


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
    """Add callbacks that depend on the built model or resumed task."""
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
