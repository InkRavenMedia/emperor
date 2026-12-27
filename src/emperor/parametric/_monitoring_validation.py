from __future__ import annotations

from typing import TYPE_CHECKING

from emperor.monitoring import MonitorSettings

if TYPE_CHECKING:
    from lightning import Trainer


class ParametricMonitorValidator(MonitorSettings.VALIDATOR):
    @staticmethod
    def validate_unique_registration(trainer: Trainer) -> None:
        from emperor.parametric._monitoring import ParametricLayerMonitorCallback

        configured_monitor_count = sum(
            isinstance(callback, ParametricLayerMonitorCallback)
            for callback in getattr(trainer, "callbacks", ())
        )
        if configured_monitor_count > 1:
            raise ValueError(
                "Only one ParametricLayerMonitorCallback may be configured per Trainer."
            )
