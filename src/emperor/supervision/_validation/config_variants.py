"""Compatibility of target rules, loss domains and optional components."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from emperor.supervision._losses import LossConfig
from emperor.supervision._losses import SupervisionLossOptions as Loss
from emperor.supervision._options import (
    MaskingOptions,
    MaskingScopeOptions,
    RelationOptions,
    TargetOptions,
    TeacherOptions,
)
from emperor.supervision._validation.config import SupervisionConfigValidator

if TYPE_CHECKING:
    from emperor.supervision._config import (
        AuxiliaryTaskDiscoverySupervisionConfig,
        JacobianMatchingSupervisionConfig,
        PairSupervisionConfig,
        RelationalDistillationSupervisionConfig,
        SupervisionConfig,
        TemporalSupervisionConfig,
    )

_SCALAR = (Loss.L1, Loss.MSE, Loss.SMOOTH_L1, Loss.HUBER, Loss.LOG_COSH, Loss.EUCLIDEAN)
_VECTOR = (*_SCALAR, Loss.COSINE)
_LATER = (
    TargetOptions.NEXT,
    TargetOptions.FUTURE,
    TargetOptions.FINAL,
    TargetOptions.LAST_K_AVERAGE,
    TargetOptions.WEIGHTED_FUTURE,
)


class EmbeddingReconstructionConfigValidator(SupervisionConfigValidator):
    LOCAL = True
    PREDICTOR = True
    TEACHER = True
    LOSSES = _VECTOR


class CompressionDistillationConfigValidator(SupervisionConfigValidator):
    PREDICTOR = True
    TEACHER = True
    LOSSES = _VECTOR

    @classmethod
    def validate_variant(cls, config: SupervisionConfig, location: str) -> None:
        super().validate_variant(config, location)
        if config.teacher_config is not None and config.teacher_config.mask_fraction:
            raise ValueError(
                f"{location}.mask_fraction cannot change the compression reference input."
            )


class JacobianMatchingConfigValidator(SupervisionConfigValidator):
    TEACHER = True
    LOSSES = _VECTOR

    @classmethod
    def validate_variant(cls, config: SupervisionConfig, location: str) -> None:
        super().validate_variant(config, location)
        epsilon = cast("JacobianMatchingSupervisionConfig", config).epsilon
        cls.validate_nonnegative(epsilon, f"{location}.epsilon")
        if epsilon == 0:
            raise ValueError(f"{location}.epsilon must be positive.")
        if (
            config.mask_config is not None
            and config.mask_config.option is not MaskingOptions.SPATIAL
        ):
            raise ValueError(
                f"{location} directional differences require the fixed task input mask."
            )


class PairConfigValidator(SupervisionConfigValidator):
    @classmethod
    def validate_variant(cls, config: SupervisionConfig, location: str) -> None:
        super().validate_variant(config, location)
        limit = cast("PairSupervisionConfig", config).max_pairs
        cls.validate_positive_integer(limit, f"{location}.max_pairs")


class RelationalDistillationConfigValidator(PairConfigValidator):
    LOCAL = True
    TEACHER = True
    LOSSES = _SCALAR

    @classmethod
    def validate_variant(cls, config: SupervisionConfig, location: str) -> None:
        super().validate_variant(config, location)
        settings = cast("RelationalDistillationSupervisionConfig", config)
        cls.validate_type(settings.relation, RelationOptions, f"{location}.relation")
        if settings.relation is RelationOptions.DISTANCE and settings.max_pairs == 1:
            raise ValueError(
                f"{location}.max_pairs must allow at least two normalized distances."
            )


class DifficultyPredictionConfigValidator(PairConfigValidator):
    LOSSES = (*_SCALAR, Loss.MARGIN_RANKING, Loss.BINARY_CROSS_ENTROPY)

    @classmethod
    def validate_variant(cls, config: SupervisionConfig, location: str) -> None:
        super().validate_variant(config, location)
        if (
            config.mask_config is not None
            and config.mask_config.option is not MaskingOptions.SPATIAL
        ):
            raise ValueError(
                f"{location} difficulty requires the task's own mask for error targets."
            )
        loss = cast(LossConfig, config.loss)
        if (
            loss.options[0] in _SCALAR
            and cast("PairSupervisionConfig", config).max_pairs != 256
        ):
            raise ValueError(f"{location}.max_pairs applies to ranking only.")


class SimilarityPreservingRoutingConfigValidator(PairConfigValidator):
    LOSSES = (Loss.MSE,)


class NeuronCooperationConfigValidator(SupervisionConfigValidator):
    LOSSES = (Loss.CROSS_ENTROPY,)


class AuxiliaryTaskDiscoveryConfigValidator(SupervisionConfigValidator):
    LOSSES = (Loss.CROSS_ENTROPY,)

    @classmethod
    def validate_variant(cls, config: SupervisionConfig, location: str) -> None:
        super().validate_variant(config, location)
        if cast(LossConfig, config.loss).terms is not None:
            raise ValueError(
                f"{location}.loss requires a single CROSS_ENTROPY for the query objective."
            )
        step = cast("AuxiliaryTaskDiscoverySupervisionConfig", config).meta_step
        cls.validate_nonnegative(step, f"{location}.meta_step")
        if step == 0:
            raise ValueError(f"{location}.meta_step must be positive.")


class TemporalConfigValidator(SupervisionConfigValidator):
    TEMPORAL = True
    TARGETS: tuple[TargetOptions, ...] = _LATER

    @classmethod
    def validate_children(cls, config: SupervisionConfig, location: str) -> None:
        super().validate_children(config, location)
        temporal = cast("TemporalSupervisionConfig", config)
        if temporal.target is TargetOptions.WEIGHTED_FUTURE:
            cls.validate_weights(temporal.future_weights, f"{location}.future_weights")

    @classmethod
    def validate_variant(cls, config: SupervisionConfig, location: str) -> None:
        temporal = cast("TemporalSupervisionConfig", config)
        target = temporal.target
        if target not in cls.TARGETS:
            allowed = ", ".join(member.name for member in cls.TARGETS)
            raise ValueError(f"{location}.target must be one of {allowed}.")
        if target is TargetOptions.LABELS:
            cls.validate_loss(config, (Loss.CROSS_ENTROPY,), location)
        else:
            cls.validate_loss(config, cls.LOSSES, location)
        cls.validate_target_source(temporal, location)
        cls.validate_offsets(temporal, location)

    @classmethod
    def validate_target_source(
        cls, config: TemporalSupervisionConfig, location: str
    ) -> None:
        cls.validate_type(
            config.clean_target_flag, bool, f"{location}.clean_target_flag"
        )
        if (
            config.mask_config is not None
            and config.mask_config.scope is MaskingScopeOptions.LOCAL
            and config.target is not TargetOptions.CURRENT
        ):
            raise ValueError(f"{location} requires a CURRENT target for LOCAL masks.")
        if config.target is TargetOptions.CURRENT and not config.clean_target_flag:
            raise ValueError(
                f"{location} CURRENT requires clean_target_flag to avoid a self-target."
            )
        if config.clean_target_flag and (
            config.target is TargetOptions.LABELS or not cls.TEACHER
        ):
            raise ValueError(
                f"{location} cannot use clean_target_flag with this target."
            )
        teacher = config.teacher_config
        if teacher is not None and not config.clean_target_flag:
            if config.target is TargetOptions.LABELS:
                cls.validate_default_teacher(teacher, location)
            elif teacher.option is TeacherOptions.EMA or teacher.mask_fraction:
                raise ValueError(
                    f"{location}.teacher_config EMA or mask_fraction requires clean_target_flag."
                )

    @classmethod
    def validate_offsets(cls, config: TemporalSupervisionConfig, location: str) -> None:
        target = config.target
        offsets = config.prediction_horizons
        if config.target_path is not None and (
            target not in (TargetOptions.NEXT, TargetOptions.FUTURE) or offsets != (1,)
        ):
            raise ValueError(
                f"{location}.target_path selects a single pair with horizon one."
            )
        if target in (
            TargetOptions.NEXT,
            TargetOptions.FUTURE,
            TargetOptions.WEIGHTED_FUTURE,
        ):
            cls.validate_steps(offsets, f"{location}.prediction_horizons")
            if target is TargetOptions.NEXT and offsets != (1,):
                raise ValueError(
                    f"{location}.prediction_horizons must be (1,) for NEXT."
                )
        elif offsets is not None:
            raise ValueError(
                f"{location}.prediction_horizons cannot be used with this target."
            )
        if target is TargetOptions.LAST_K_AVERAGE:
            cls.validate_positive_integer(config.last_k, f"{location}.last_k")
        elif config.last_k is not None:
            raise ValueError(f"{location}.last_k requires LAST_K_AVERAGE.")
        weights = config.future_weights
        if target is TargetOptions.WEIGHTED_FUTURE:
            if len(weights or ()) != len(offsets or ()):
                raise ValueError(
                    f"{location}.future_weights requires one weight per horizon."
                )
        elif weights is not None:
            raise ValueError(f"{location}.future_weights requires WEIGHTED_FUTURE.")


class FuturePredictionConfigValidator(TemporalConfigValidator):
    PREDICTOR = True
    TEACHER = True
    LOSSES = _VECTOR


class ClassificationConsistencyConfigValidator(TemporalConfigValidator):
    LOCAL = True
    TEACHER = True
    TARGETS = (*_LATER, TargetOptions.CURRENT, TargetOptions.LABELS)
    LOSSES = (Loss.KL_DIVERGENCE, Loss.JS_DIVERGENCE)


class ImprovementPredictionConfigValidator(TemporalConfigValidator):
    LOSSES = _SCALAR
