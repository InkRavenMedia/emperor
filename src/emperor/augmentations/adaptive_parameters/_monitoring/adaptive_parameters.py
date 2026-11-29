from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from lightning.pytorch.callbacks import Callback

from emperor.monitoring import MonitorEmissionPolicy

from .parameter_diagnostics import (
    AdaptiveParameterSlot,
    _AdaptiveParameterObservation,
    _collect_parameter_metrics,
)

if TYPE_CHECKING:
    from lightning import LightningModule, Trainer
    from torch import Tensor
    from torch.nn import Module
    from torch.utils.hooks import RemovableHandle


def _capture_parameter_observation(
    inputs: tuple[object, ...],
    output: Tensor,
) -> _AdaptiveParameterObservation:
    detached_output = output.detach()
    base = inputs[0].detach() if inputs and torch.is_tensor(inputs[0]) else None
    delta = detached_output - base if base is not None else None
    return _AdaptiveParameterObservation(output=detached_output, base=base, delta=delta)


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
        from emperor.augmentations.adaptive_parameters._augmentation import (
            AdaptiveParameterAugmentation,
        )

        self.__cleanup()
        for augmentation_path, augmentation in pl_module.named_modules():
            if not isinstance(augmentation, AdaptiveParameterAugmentation):
                continue
            grouping = augmentation.grouping_config
            if grouping is not None and grouping.chunk_size is not None:
                self._hooks.append(
                    augmentation.register_forward_hook(
                        self.__grouping_hook(augmentation_path, pl_module)
                    )
                )
            self.__attach_option_hooks(
                augmentation_path,
                augmentation,
                pl_module,
                suppress_input_adaptivity=(
                    augmentation.adaptive_parameter_grouping_enabled
                ),
            )

    def __grouping_hook(self, path, pl_module):
        def observe(augmentation, inputs, output):
            if (
                not self.log_internal_stats
                or pl_module.global_step % self.log_every_n_steps
            ):
                return
            real_rows = output.size(0)
            grouping = augmentation.grouping_config
            size = grouping.chunk_size
            length = grouping.sequence_length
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
                pl_module.log(
                    f"{path}/grouping/batch/{name}",
                    output.new_tensor(value, dtype=torch.int64).detach(),
                )

        return observe

    def __attach_option_hooks(
        self,
        augmentation_path: str,
        augmentation: Module,
        pl_module: LightningModule,
        *,
        suppress_input_adaptivity: bool,
    ) -> None:
        for attribute_name, metric_slot in self._OPTION_SLOTS:
            option = getattr(augmentation, attribute_name)
            if option is None:
                continue
            self._hooks.append(
                option.register_forward_hook(
                    self.__make_forward_hook(
                        augmentation_path,
                        metric_slot,
                        pl_module,
                        suppress_input_adaptivity=suppress_input_adaptivity,
                    )
                )
            )

    def __make_forward_hook(
        self,
        augmentation_path: str,
        slot: AdaptiveParameterSlot,
        pl_module: LightningModule,
        *,
        suppress_input_adaptivity: bool,
    ) -> Callable[[Module, tuple[object, ...], object], None]:
        def log_option_output(
            option: Module,
            inputs: tuple[object, ...],
            output: object,
        ) -> None:
            global_step = pl_module.global_step
            if global_step % self.log_every_n_steps != 0:
                return
            if not torch.is_tensor(output):
                return
            observation = _capture_parameter_observation(inputs, output)
            self.__emit_observation(
                pl_module,
                augmentation_path,
                slot,
                option,
                observation,
                suppress_input_adaptivity=suppress_input_adaptivity,
            )

        return log_option_output

    def __emit_observation(
        self,
        pl_module: LightningModule,
        augmentation_path: str,
        slot: AdaptiveParameterSlot,
        option: Module,
        observation: _AdaptiveParameterObservation,
        *,
        suppress_input_adaptivity: bool,
    ) -> None:
        metric_prefix = f"{augmentation_path}/{slot}/batch"
        experiment = getattr(pl_module.logger, "experiment", None)
        diagnostic_facts = _collect_parameter_metrics(
            slot,
            option,
            observation,
            include_internal_stats=self.log_internal_stats,
            include_histograms=self.log_histograms and experiment is not None,
            suppress_input_adaptivity=suppress_input_adaptivity,
        )
        for metric in diagnostic_facts.scalars:
            pl_module.log(f"{metric_prefix}/{metric.suffix}", metric.value)
        if experiment is None:
            return
        global_step = pl_module.global_step
        for histogram in diagnostic_facts.histograms:
            self._emission_policy.emit_histogram(
                experiment,
                f"{metric_prefix}/{histogram.suffix}",
                histogram.value,
                global_step,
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
