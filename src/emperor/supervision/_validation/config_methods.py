from __future__ import annotations

from sys import float_info
from typing import TYPE_CHECKING

from emperor.supervision._options import (
    GradientOptions,
    MaskingOptions,
    MaskingScopeOptions,
    PredictorOptions,
    TeacherOptions,
)

if TYPE_CHECKING:
    from emperor.supervision._methods import (
        MaskingConfig,
        PredictorConfig,
        TeacherConfig,
    )


class SettingValidationMixin:
    @staticmethod
    def validate_type(value: object, expected: type, field: str) -> None:
        if not isinstance(value, expected):
            raise TypeError(f"{field} requires a {expected.__name__}.")

    @staticmethod
    def validate_positive_integer(value: object, field: str) -> None:
        if type(value) is not int or value < 1:
            raise ValueError(f"{field} must be a positive integer.")

    @staticmethod
    def validate_nonnegative(value: object, field: str) -> None:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not 0 <= value <= float_info.max
        ):
            raise ValueError(f"{field} must be finite and nonnegative.")

    @classmethod
    def validate_fraction(cls, value: float, field: str) -> None:
        cls.validate_nonnegative(value, field)
        if value > 1:
            raise ValueError(f"{field} must be at most one.")


class MaskingConfigValidator(SettingValidationMixin):
    @classmethod
    def validate(cls, config: MaskingConfig, *, location: str) -> None:
        cls.validate_type(config.scope, MaskingScopeOptions, f"{location}.scope")
        cls.validate_type(config.option, MaskingOptions, f"{location}.option")
        if (
            config.scope is MaskingScopeOptions.LOCAL
            and config.option is MaskingOptions.SPATIAL
        ):
            raise ValueError(f"{location} cannot use SPATIAL masks at LOCAL sites.")
        if config.ratio is not None:
            cls.validate_fraction(config.ratio, f"{location}.ratio")
            if config.option is MaskingOptions.SPATIAL:
                raise ValueError(
                    f"{location}.ratio is inherited for SPATIAL masks. Set the spatial ratio on the task."
                )


class TeacherConfigValidator(SettingValidationMixin):
    @classmethod
    def validate(cls, config: TeacherConfig, *, location: str) -> None:
        cls.validate_type(config.option, TeacherOptions, f"{location}.option")
        cls.validate_type(config.gradient, GradientOptions, f"{location}.gradient")
        # TeacherConfig.resolved supplies both defaults before validating.
        assert config.mask_fraction is not None
        cls.validate_fraction(config.mask_fraction, f"{location}.mask_fraction")
        if config.option is TeacherOptions.EMA:
            if config.gradient is GradientOptions.BOTH:
                raise ValueError(f"{location} cannot use BOTH gradients with EMA.")
            assert config.ema_decay is not None
            cls.validate_fraction(config.ema_decay, f"{location}.ema_decay")
            if config.ema_decay == 1:
                raise ValueError(f"{location}.ema_decay must be below one.")
        elif config.ema_decay is not None:
            raise ValueError(f"{location}.ema_decay requires an EMA teacher.")


class PredictorConfigValidator(SettingValidationMixin):
    @classmethod
    def validate(cls, config: PredictorConfig, *, location: str) -> None:
        cls.validate_type(config.option, PredictorOptions, f"{location}.option")
        if config.hidden_dim is not None:
            if config.option not in (PredictorOptions.MLP, PredictorOptions.RESIDUAL):
                raise ValueError(f"{location}.hidden_dim requires MLP or RESIDUAL.")
            cls.validate_positive_integer(config.hidden_dim, f"{location}.hidden_dim")
