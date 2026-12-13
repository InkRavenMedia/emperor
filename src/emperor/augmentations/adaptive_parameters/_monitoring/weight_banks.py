from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from lightning.pytorch.callbacks import Callback

from emperor.monitoring import (
    MonitorEmissionPolicy,
    MonitorTensorHistory,
)

from .bank_diagnostics import WeightBankDiagnosticFacts

if TYPE_CHECKING:
    from lightning import LightningModule, Trainer
    from torch import Tensor
    from torch.nn import Module
    from torch.utils.hooks import RemovableHandle


@dataclass(frozen=True)
class BankLogitsCapture:
    module_name: str
    latest: dict[str, Tensor]

    def __call__(
        self,
        _generator: Module,
        _inputs: tuple[object, ...],
        output: object,
    ) -> None:
        logits = output if torch.is_tensor(output) else getattr(output, "hidden", None)
        if torch.is_tensor(logits):
            self.latest[self.module_name] = logits.detach()


class WeightBankUtilizationMonitorCallback(Callback):
    DEAD_SLOT_UTILIZATION_FLOOR = 1e-4

    def __init__(
        self,
        log_every_n_steps: int = 100,
        history_size: int = 128,
        log_per_slot_scalars: bool = False,
    ) -> None:
        super().__init__()
        self.__validate_positive("log_every_n_steps", log_every_n_steps)
        self.__validate_positive("history_size", history_size)
        self.log_every_n_steps = log_every_n_steps
        self.history_size = history_size
        self.log_per_slot_scalars = log_per_slot_scalars
        self._hooks: list[RemovableHandle] = []
        self._bank_modules: list[tuple[str, Module]] = []
        self._utilization_history: dict[str, MonitorTensorHistory] = {}
        self._last_bank_logits: dict[str, Tensor] = {}
        self._emission_policy = MonitorEmissionPolicy()

    @staticmethod
    def __validate_positive(option_name: str, value: int) -> None:
        if value <= 0:
            raise ValueError(f"{option_name} must be greater than 0.")

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self.__cleanup()
        try:
            self.__observe_banks(pl_module)
        except BaseException:
            self.__cleanup()
            raise

    def __observe_banks(self, pl_module: LightningModule) -> None:
        for module_name, bank_module in cast(
            "Iterator[tuple[str, Module]]", pl_module.named_modules()
        ):
            if not self.__is_weighted_bank_module(bank_module):
                continue
            self._bank_modules.append((module_name, bank_module))
            self._utilization_history[module_name] = MonitorTensorHistory(
                self.history_size
            )
            generator_model = bank_module.model
            self._hooks.append(
                generator_model.register_forward_hook(
                    BankLogitsCapture(module_name, self._last_bank_logits)
                )
            )

    @staticmethod
    def __is_weighted_bank_module(module: Module) -> bool:
        from emperor.augmentations.adaptive_parameters._biases.variants.weighted_bank import (
            WeightedBankDynamicBias,
        )

        from .._biases.variants.matrix_mixture import MatrixBiasMixture
        from .._weights.variants.layered_weighted_bank import (
            LayeredWeightedBankDynamicWeight,
        )
        from .._weights.variants.matrix_mixture import MatrixWeightsMixture
        from .._weights.variants.soft_weighted_bank import (
            SoftWeightedBankDynamicWeight,
        )

        return isinstance(
            module,
            (
                MatrixWeightsMixture,
                MatrixBiasMixture,
                LayeredWeightedBankDynamicWeight,
                SoftWeightedBankDynamicWeight,
                WeightedBankDynamicBias,
            ),
        )

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        if batch_idx % self.log_every_n_steps != 0:
            self._last_bank_logits.clear()
            return
        for module_name, bank_module in self._bank_modules:
            bank_logits = self._last_bank_logits.pop(module_name, None)
            if bank_logits is None or bank_logits.numel() == 0:
                continue
            diagnostic_facts = WeightBankDiagnosticFacts.collect(
                bank_module,
                bank_logits,
                dead_slot_utilization_floor=self.DEAD_SLOT_UTILIZATION_FLOOR,
                include_per_slot_scalars=self.log_per_slot_scalars,
            )
            if diagnostic_facts is None:
                continue
            self.__emit_diagnostic_facts(
                pl_module,
                module_name,
                diagnostic_facts,
            )

    def __emit_diagnostic_facts(
        self,
        pl_module: LightningModule,
        module_name: str,
        diagnostic_facts: WeightBankDiagnosticFacts,
    ) -> None:
        metric_prefix = f"{module_name}/bank"
        for metric in diagnostic_facts.scalars:
            pl_module.log(f"{metric_prefix}/{metric.suffix}", metric.value)
        experiment = getattr(pl_module.logger, "experiment", None)
        if experiment is None:
            return
        global_step = pl_module.global_step
        self._utilization_history[module_name].append(
            diagnostic_facts.per_slot_utilization
        )
        self._emission_policy.emit_histogram(
            experiment,
            f"{metric_prefix}/histogram/utilization",
            diagnostic_facts.per_slot_utilization,
            global_step,
        )
        self._emission_policy.emit_history_heatmap(
            experiment,
            f"{metric_prefix}/heatmap/utilization",
            self._utilization_history[module_name],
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
        self._bank_modules.clear()
        self._utilization_history.clear()
        self._last_bank_logits.clear()
        self._emission_policy.clear()
