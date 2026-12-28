"""Reusable settings for the view, target and prediction head of one objective."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Self

from emperor.config import ConfigBase, optional_field
from emperor.supervision._options import (
    GradientOptions,
    MaskingOptions,
    MaskingScopeOptions,
    PredictorOptions,
    TeacherOptions,
)
from emperor.supervision._validation.config_methods import (
    MaskingConfigValidator,
    PredictorConfigValidator,
    TeacherConfigValidator,
)


@dataclass(kw_only=True)
class MaskingConfig(ConfigBase):
    VALIDATOR = MaskingConfigValidator

    scope: MaskingScopeOptions | None = optional_field(
        "INPUT uses one task mask. LOCAL masks the input to each selected component."
    )
    option: MaskingOptions | None = optional_field(
        "Default to the task mask (SPATIAL) on input and whole TOKENS locally."
    )
    ratio: float | None = optional_field(
        "Fraction to hide, from zero to one. Inherit the task ratio on input or use 0.2 locally."
    )

    def resolved(self, *, location: str = "mask_config") -> Self:
        scope = MaskingScopeOptions.INPUT if self.scope is None else self.scope
        local = scope is MaskingScopeOptions.LOCAL
        default = MaskingOptions.TOKENS if local else MaskingOptions.SPATIAL
        settings = replace(
            self,
            scope=scope,
            option=default if self.option is None else self.option,
            ratio=0.2 if local and self.ratio is None else self.ratio,
        )
        self.VALIDATOR.validate(settings, location=location)
        return settings


@dataclass(kw_only=True)
class TeacherConfig(ConfigBase):
    VALIDATOR = TeacherConfigValidator

    option: TeacherOptions | None = optional_field(
        "SHARED uses the same parameters (default). EMA uses a moving average."
    )
    gradient: GradientOptions | None = optional_field(
        "STUDENT stops guidance gradients through targets by default. BOTH permits joint gradients."
    )
    ema_decay: float | None = optional_field(
        "EMA coefficient per successful optimizer step, in [0, 1). Default 0.99."
    )
    mask_fraction: float | None = optional_field(
        "Fraction of the student input mask retained for the teacher. Zero gives a clean reference."
    )

    def resolved(self, *, location: str = "teacher_config") -> Self:
        decay = self.ema_decay
        if self.option is TeacherOptions.EMA and decay is None:
            decay = 0.99
        settings = replace(
            self,
            option=TeacherOptions.SHARED if self.option is None else self.option,
            gradient=GradientOptions.STUDENT
            if self.gradient is None
            else self.gradient,
            ema_decay=decay,
            mask_fraction=0.0 if self.mask_fraction is None else self.mask_fraction,
        )
        self.VALIDATOR.validate(settings, location=location)
        return settings


@dataclass(kw_only=True)
class PredictorConfig(ConfigBase):
    VALIDATOR = PredictorConfigValidator

    option: PredictorOptions | None = optional_field(
        "DIRECT compares unchanged vectors. LINEAR, MLP and RESIDUAL use learned predictions."
    )
    hidden_dim: int | None = optional_field(
        "Positive hidden feature width for MLP predictions."
    )

    def resolved(
        self,
        default: PredictorOptions = PredictorOptions.DIRECT,
        *,
        location: str = "predictor_config",
    ) -> Self:
        settings = replace(self, option=default if self.option is None else self.option)
        self.VALIDATOR.validate(settings, location=location)
        return settings
