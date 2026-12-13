from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, cast

import torch
from lightning.pytorch.callbacks import Callback

from emperor.monitoring import MonitorEmissionPolicy

from .._grouping.options import AdaptiveParameterGroupingScopeOptions
from .parameter_diagnostics import (
    AdaptiveParameterDiagnosticFacts,
    AdaptiveParameterObservation,
    AdaptiveParameterSlot,
)

if TYPE_CHECKING:
    from lightning import LightningModule, Trainer
    from torch import Tensor
    from torch.nn import Module
    from torch.utils.hooks import RemovableHandle

    from .._augmentation import AdaptiveParameterAugmentation
    from .._grouping.config import GroupingConfig


@dataclass(frozen=True)
class _AugmentationObserver:
    """One fit registration shares the host and prefix across its option hooks."""

    path: str
    host: LightningModule
    monitor: AdaptiveParameterMonitorCallback
    emission: MonitorEmissionPolicy
    suppress_input_adaptivity: bool

    def observe_grouping(
        self,
        augmentation: AdaptiveParameterAugmentation,
        _inputs: tuple[object, ...],
        output: Tensor,
    ) -> None:
        if (
            not self.monitor.log_internal_stats
            or self.host.global_step % self.monitor.log_every_n_steps
        ):
            return

        real_rows = output.size(0)
        # Only fixed-size groups register this hook.
        grouping = cast("GroupingConfig", augmentation.grouping_config)
        size = cast(int, grouping.chunk_size)
        # A recurrent scorer can group all rows even inside a slot layout.
        length = (
            grouping.effective_sequence_length()
            if grouping.scope is AdaptiveParameterGroupingScopeOptions.SEQUENCE
            else None
        )
        contexts = (
            (real_rows + size - 1) // size
            if length is None
            else (real_rows // length) * ((length + size - 1) // size)
        )
        for name, value in (
            ("real_row_count", real_rows),
            ("context_count", contexts),
            ("padding_row_count", contexts * size - real_rows),
        ):
            self.host.log(
                f"{self.path}/grouping/batch/{name}",
                output.new_tensor(value, dtype=torch.int64).detach(),
            )

    def observe_option(
        self,
        slot: AdaptiveParameterSlot,
        option: Module,
        inputs: tuple[object, ...],
        output: object,
    ) -> None:
        if (
            self.host.global_step % self.monitor.log_every_n_steps
            or not torch.is_tensor(output)
        ):
            return

        observation = AdaptiveParameterObservation.capture(inputs, output)
        experiment = getattr(self.host.logger, "experiment", None)
        facts = AdaptiveParameterDiagnosticFacts.collect(
            slot,
            option,
            observation,
            include_internal_stats=self.monitor.log_internal_stats,
            include_histograms=self.monitor.log_histograms and experiment is not None,
            suppress_input_adaptivity=self.suppress_input_adaptivity,
        )
        metric_prefix = f"{self.path}/{slot}/batch"
        for metric in facts.scalars:
            self.host.log(f"{metric_prefix}/{metric.suffix}", metric.value)
        if experiment is None:
            return
        global_step = self.host.global_step
        for histogram in facts.histograms:
            self.emission.emit_histogram(
                experiment,
                f"{metric_prefix}/{histogram.suffix}",
                histogram.value,
                global_step,
            )


class AdaptiveParameterMonitorCallback(Callback):
    _OPTION_SLOTS: tuple[tuple[str, AdaptiveParameterSlot], ...] = (
        ("weight_model", "weight"),
        ("diagonal_model", "diagonal"),
        ("bias_model", "bias"),
        ("mask_model", "mask"),
    )

    def __init__(
        self,
        log_every_n_steps: int = 100,
        log_histograms: bool = False,
        log_internal_stats: bool = True,
    ) -> None:
        super().__init__()
        if log_every_n_steps <= 0:
            raise ValueError("log_every_n_steps must be greater than 0.")
        self.log_every_n_steps = log_every_n_steps
        self.log_histograms = log_histograms
        self.log_internal_stats = log_internal_stats
        self._hooks: list[RemovableHandle] = []
        self._emission_policy = MonitorEmissionPolicy()

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.__cleanup()
        try:
            self.__observe_augmentations(pl_module)
        except BaseException:
            self.__cleanup()
            raise

    def __observe_augmentations(self, pl_module: LightningModule) -> None:
        from emperor.augmentations.adaptive_parameters._augmentation import (
            AdaptiveParameterAugmentation,
        )

        for augmentation_path, augmentation in cast(
            "Iterator[tuple[str, Module]]", pl_module.named_modules()
        ):
            if not isinstance(augmentation, AdaptiveParameterAugmentation):
                continue
            observer = _AugmentationObserver(
                path=augmentation_path,
                host=pl_module,
                monitor=self,
                emission=self._emission_policy,
                suppress_input_adaptivity=augmentation.adaptive_parameter_grouping_enabled,
            )
            grouping = augmentation.grouping_config
            if grouping is not None and grouping.chunk_size is not None:
                self._hooks.append(
                    augmentation.register_forward_hook(observer.observe_grouping)
                )
            for attribute_name, metric_slot in self._OPTION_SLOTS:
                option = getattr(augmentation, attribute_name)
                if option is not None:
                    self._hooks.append(
                        option.register_forward_hook(
                            partial(observer.observe_option, metric_slot)
                        )
                    )

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.__cleanup()

    def on_exception(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        exception: BaseException,
    ) -> None:
        self.__cleanup()

    def __cleanup(self) -> None:
        for hook_handle in self._hooks:
            hook_handle.remove()
        self._hooks.clear()
        self._emission_policy.clear()
