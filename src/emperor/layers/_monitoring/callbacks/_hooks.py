"""Registration, cleanup and sampling shared by layer monitors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import torch
from lightning.pytorch.callbacks import Callback

from emperor.monitoring import MonitorMethodBindings

if TYPE_CHECKING:
    from lightning import LightningModule, Trainer
    from torch import Tensor
    from torch.utils.hooks import RemovableHandle


class LayerMonitorCallback(Callback, ABC):
    """Own the hooks and method replacements installed during one fit."""

    def __init__(self, log_every_n_steps: int) -> None:
        super().__init__()
        self._validate_positive_option("log_every_n_steps", log_every_n_steps)
        self.log_every_n_steps = log_every_n_steps
        self._hooks: list[RemovableHandle] = []
        self._wrapped_methods: list[MonitorMethodBindings] = []

    @staticmethod
    def _validate_positive_option(option_name: str, value: object) -> None:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{option_name} must be a positive integer, "
                f"received {type(value).__name__}."
            )
        if value <= 0:
            raise ValueError(f"{option_name} must be greater than 0.")

    def _should_sample(self, pl_module: LightningModule) -> bool:
        global_step = getattr(pl_module, "global_step", 0)
        return global_step % self.log_every_n_steps == 0

    @staticmethod
    def hidden_tensor(output: object) -> Tensor | None:
        if torch.is_tensor(output):
            return output
        hidden = getattr(output, "hidden", None)
        return hidden if torch.is_tensor(hidden) else None

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._cleanup()
        try:
            self._attach(pl_module)
        except BaseException:
            self._cleanup()
            raise

    @abstractmethod
    def _attach(self, pl_module: LightningModule) -> None:
        """Register observations on the supported components of this model."""

    def _replace_method(
        self,
        owner: object,
        method_name: str,
        monitor: Callable[..., object],
        *bindings: object,
    ) -> None:
        registration = MonitorMethodBindings(owner)
        registration.observe(method_name, partial(monitor, *bindings))
        self._wrapped_methods.append(registration)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        self._cleanup()

    def on_exception(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        exception: BaseException,
    ) -> None:
        self._cleanup()

    def _cleanup(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        for replacement in reversed(self._wrapped_methods):
            replacement.restore()
        self._wrapped_methods.clear()
