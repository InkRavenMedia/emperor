from __future__ import annotations

from typing import TYPE_CHECKING

from lightning.pytorch.callbacks import Callback

from emperor.linears._monitoring.capture import _LinearCaptureLifecycle
from emperor.linears._monitoring.emitter import _LinearMetricEmitter
from emperor.linears._monitoring.validation import LinearMonitorValidator

if TYPE_CHECKING:
    from lightning import LightningModule, Trainer
    from torch.optim import Optimizer


class LinearMonitorCallback(Callback):
    VALIDATOR = LinearMonitorValidator

    DEAD_FEATURE_RELATIVE_FLOOR = _LinearMetricEmitter.DEAD_FEATURE_RELATIVE_FLOOR

    def __init__(
        self,
        log_every_n_steps: int = 100,
        log_weight_conditioning: bool = False,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_log_interval(log_every_n_steps)
        self.VALIDATOR.validate_weight_conditioning(log_weight_conditioning)

        self._emitter = _LinearMetricEmitter(self.DEAD_FEATURE_RELATIVE_FLOOR)
        self._capture = _LinearCaptureLifecycle(
            log_every_n_steps,
            log_weight_conditioning,
            self._emitter,
        )

    @property
    def log_every_n_steps(self) -> int:
        return self._capture.log_every_n_steps

    @log_every_n_steps.setter
    def log_every_n_steps(self, value: int) -> None:
        self.VALIDATOR.validate_log_interval(value)
        self._capture.log_every_n_steps = value

    @property
    def log_weight_conditioning(self) -> bool:
        return self._capture.log_weight_conditioning

    @log_weight_conditioning.setter
    def log_weight_conditioning(self, value: bool) -> None:
        self.VALIDATOR.validate_weight_conditioning(value)
        self._capture.log_weight_conditioning = value

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._capture.begin_fit(trainer, pl_module)

    def on_train_batch_start(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        batch: object,
        batch_idx: int,
    ) -> None:
        self._capture.begin_train_batch(trainer, pl_module)

    def on_train_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,
        batch: object,
        batch_idx: int,
    ) -> None:
        self._capture.finish_train_batch(trainer, pl_module)

    def on_before_optimizer_step(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        optimizer: Optimizer,
    ) -> None:
        self._capture.before_optimizer_step(trainer, pl_module, optimizer)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._capture.close()

    def on_exception(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        exception: BaseException,
    ) -> None:
        self._capture.close()
