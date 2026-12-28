"""Stateless selection and schedule checks shared by supervision objectives."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from emperor.config import ConfigBase
from emperor.supervision._losses import LossConfig, SupervisionLossOptions
from emperor.supervision._methods import MaskingConfig, PredictorConfig, TeacherConfig
from emperor.supervision._options import (
    FrequencyOptions,
    GradientOptions,
    MaskingScopeOptions,
    PredictorOptions,
    ReductionOptions,
    SupervisionOptions,
    TeacherOptions,
)
from emperor.supervision._validation.config_methods import SettingValidationMixin

if TYPE_CHECKING:
    from emperor.supervision._config import SupervisionConfig


class SupervisionConfigValidator(SettingValidationMixin):
    LOCAL = False
    PREDICTOR = False
    TEACHER = False
    TEMPORAL = False
    LOSSES: tuple[SupervisionLossOptions, ...] = ()

    @classmethod
    def validate_selection(
        cls,
        configs: object,
        option: SupervisionOptions | None,
        weight: float | None,
        loss: SupervisionLossOptions | LossConfig | None,
        location: str,
    ) -> None:
        from emperor.supervision._config import (
            SupervisionConfig,
            SupervisionGroupConfig,
        )

        if configs is None:
            if option is None and (weight is not None or loss is not None):
                raise ValueError(
                    f"{location} weight or loss requires a supervision option."
                )
            if option is not None:
                cls.validate_type(option, SupervisionOptions, f"{location}.option")
            return
        if option is not None or weight is not None or loss is not None:
            raise ValueError(
                f"{location} configs conflict with shorthand option, weight or loss."
            )
        if isinstance(configs, SupervisionGroupConfig):
            configs = configs.configs
        if not isinstance(configs, (tuple, list)):
            raise TypeError(
                f"{location} configs must be a list or tuple of SupervisionConfig."
            )
        for index, config in enumerate(
            cast(tuple[object, ...] | list[object], configs)
        ):
            cls.validate_type(config, SupervisionConfig, f"{location}[{index}]")

    @staticmethod
    def validate_assignment(value: object, option: SupervisionOptions | None) -> None:
        if value is not option:
            raise ValueError("A concrete supervision config cannot change its option.")

    @staticmethod
    def validate_overrides(
        config: SupervisionConfig, overrides: ConfigBase | None, location: str
    ) -> None:
        from emperor.supervision._config import SupervisionConfig

        if overrides is None:
            return
        if not isinstance(overrides, SupervisionConfig):
            raise TypeError(f"{location} overrides require a SupervisionConfig.")
        if (
            config.OPTION is not None
            and overrides.option is not None
            and overrides.option is not config.OPTION
        ):
            raise ValueError(
                f"{location}.{config.OPTION.name} cannot override its option."
            )
        if config.OPTION is None and overrides.OPTION is not None:
            raise ValueError(
                f"{location} cannot store concrete option fields on a generic template."
            )

    @classmethod
    def validate_children(cls, config: SupervisionConfig, location: str) -> None:
        for name, child, expected in (
            ("mask_config", config.mask_config, MaskingConfig),
            ("teacher_config", config.teacher_config, TeacherConfig),
            ("predictor_config", config.predictor_config, PredictorConfig),
        ):
            if child is not None:
                cls.validate_type(child, expected, f"{location}.{name}")

    @classmethod
    def validate(
        cls, config: SupervisionConfig, *, location: str = "supervision"
    ) -> None:
        cls.validate_nonnegative(config.weight, f"{location}.weight")
        for name, width in (
            ("input_dim", config.input_dim),
            ("num_classes", config.num_classes),
        ):
            if width is not None:
                cls.validate_positive_integer(width, f"{location}.{name}")
        cls.validate_type(config.diagnostics_flag, bool, f"{location}.diagnostics_flag")
        cls.validate_type(config.normalize_flag, bool, f"{location}.normalize_flag")
        if config.normalize_flag and config.input_dim == 1:
            raise ValueError(
                f"{location}.normalize_flag requires at least two features."
            )
        if not isinstance(config.path, str) or not config.path.strip():
            raise ValueError(f"{location}.path must be a nonempty site name or glob.")
        if config.target_path is not None and (
            not cls.TEMPORAL
            or not isinstance(cast(object, config.target_path), str)
            or not config.target_path.strip()
            or config.target_path == config.path
        ):
            raise ValueError(
                f"{location}.target_path requires a temporal objective and distinct source and target paths."
            )
        cls.validate_schedule(config, location)
        cls.validate_components(config, location)
        cls.validate_variant(config, location)

    @classmethod
    def validate_components(cls, config: SupervisionConfig, location: str) -> None:
        predictor, mask, teacher = (
            config.predictor_config,
            config.mask_config,
            config.teacher_config,
        )
        if not cls.PREDICTOR:
            if (
                predictor is not None
                and predictor.option is not PredictorOptions.DIRECT
            ):
                raise ValueError(f"{location} does not use a custom predictor_config.")
            if config.normalize_flag:
                raise ValueError(f"{location} does not support normalize_flag.")
        assert teacher is not None
        if mask is not None and mask.scope is MaskingScopeOptions.LOCAL:
            if (
                not cls.LOCAL
                or teacher.option is not TeacherOptions.SHARED
                or teacher.mask_fraction
            ):
                raise ValueError(
                    f"{location} cannot use this LOCAL configuration. It needs a compatible objective and a shared, unmasked teacher."
                )
        if not cls.TEACHER:
            cls.validate_default_teacher(teacher, location)

    @staticmethod
    def validate_default_teacher(teacher: TeacherConfig, location: str) -> None:
        if (
            teacher.option is not TeacherOptions.SHARED
            or teacher.gradient is not GradientOptions.STUDENT
            or teacher.mask_fraction
        ):
            raise ValueError(f"{location} does not use a custom teacher_config.")

    @classmethod
    def validate_variant(cls, config: SupervisionConfig, location: str) -> None:
        cls.validate_loss(config, cls.LOSSES, location)

    @staticmethod
    def validate_loss(
        config: SupervisionConfig,
        choices: tuple[SupervisionLossOptions, ...],
        location: str,
    ) -> None:
        loss = config.loss
        if not isinstance(loss, LossConfig) or any(
            option not in choices for option in loss.options
        ):
            allowed = ", ".join(member.name for member in choices)
            raise ValueError(f"{location}.loss must use {allowed}.")

    @classmethod
    def validate_schedule(cls, config: SupervisionConfig, location: str) -> None:
        frequency = config.frequency
        cls.validate_type(frequency, FrequencyOptions, f"{location}.frequency")
        cls.validate_type(config.reduction, ReductionOptions, f"{location}.reduction")
        if frequency is FrequencyOptions.SELECTED:
            cls.validate_steps(config.steps, f"{location}.steps")
        elif config.steps is not None:
            raise ValueError(f"{location}.steps requires SELECTED frequency.")
        if frequency is FrequencyOptions.INTERVAL:
            cls.validate_positive_integer(config.interval, f"{location}.interval")
        elif config.interval is not None:
            raise ValueError(f"{location}.interval requires INTERVAL frequency.")
        if config.random_probability is not None:
            field = f"{location}.random_probability"
            if frequency is not FrequencyOptions.RANDOM:
                raise ValueError(f"{field} requires RANDOM frequency.")
            cls.validate_fraction(config.random_probability, field)
            if config.random_probability == 0:
                raise ValueError(f"{field} must be positive.")
        if config.reduction is ReductionOptions.WEIGHTED_MEAN:
            cls.validate_weights(config.event_weights, f"{location}.event_weights")
        elif config.event_weights is not None:
            raise ValueError(f"{location}.event_weights requires WEIGHTED_MEAN.")

    @classmethod
    def validate_steps(cls, steps: tuple[int, ...] | None, field: str) -> None:
        if not isinstance(cast(object, steps), tuple) or not steps:
            raise ValueError(f"{field} requires a nonempty tuple.")
        for step in steps:
            cls.validate_positive_integer(step, field)
        if len(set(steps)) != len(steps):
            raise ValueError(f"{field} must contain distinct steps.")

    @classmethod
    def validate_weights(cls, weights: tuple[float, ...] | None, field: str) -> None:
        if not isinstance(cast(object, weights), tuple) or not weights:
            raise ValueError(f"{field} requires a nonempty tuple.")
        for weight in weights:
            cls.validate_nonnegative(weight, field)
        if not any(weights):
            raise ValueError(f"{field} needs at least one positive weight.")
