"""Typed supervision templates and their only objective selection path."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, ClassVar, Self, cast

from emperor.config import ConfigBase, optional_field
from emperor.supervision._losses import LossConfig, SupervisionLossOptions
from emperor.supervision._methods import MaskingConfig, PredictorConfig, TeacherConfig
from emperor.supervision._options import (
    FrequencyOptions,
    MaskingScopeOptions,
    PredictorOptions,
    ReductionOptions,
    RelationOptions,
    SupervisionOptions,
    TargetOptions,
)
from emperor.supervision._validation.config import SupervisionConfigValidator
from emperor.supervision._validation.config_variants import (
    AuxiliaryTaskDiscoveryConfigValidator,
    ClassificationConsistencyConfigValidator,
    CompressionDistillationConfigValidator,
    DifficultyPredictionConfigValidator,
    EmbeddingReconstructionConfigValidator,
    FuturePredictionConfigValidator,
    ImprovementPredictionConfigValidator,
    JacobianMatchingConfigValidator,
    NeuronCooperationConfigValidator,
    RelationalDistillationConfigValidator,
    SimilarityPreservingRoutingConfigValidator,
)

if TYPE_CHECKING:
    from emperor.supervision._base import Supervision


@dataclass(kw_only=True)
class SupervisionGroupConfig(ConfigBase):
    """Top-level package JSON envelope for a sequence of typed objectives."""

    configs: tuple[SupervisionConfig, ...] | list[SupervisionConfig] | None = (
        optional_field(
            "Independent objectives in execution order at the selected level."
        )
    )


@dataclass(kw_only=True)
class SupervisionConfig(ConfigBase):
    VALIDATOR: ClassVar[type[SupervisionConfigValidator]] = SupervisionConfigValidator
    OPTION: ClassVar[SupervisionOptions | None] = None
    DEFAULT_PREDICTOR: ClassVar[PredictorOptions] = PredictorOptions.DIRECT
    DEFAULT_LOSS: ClassVar[SupervisionLossOptions] = SupervisionLossOptions.SMOOTH_L1

    option: SupervisionOptions | None = optional_field(
        "Objective to build. Concrete configuration classes select their own option."
    )
    input_dim: int | None = optional_field(
        "Feature width supplied by the selected site."
    )
    num_classes: int | None = optional_field(
        "Class count supplied by the task readout."
    )
    path: str | None = optional_field(
        "Glob selecting named sites. Default * selects all at this level."
    )
    target_path: str | None = optional_field(
        "Explicit later layer paired with a named source layer."
    )
    weight: float | None = optional_field(
        "Nonnegative multiplier applied once after reduction. Default 0.1."
    )
    loss: SupervisionLossOptions | LossConfig | None = optional_field(
        "A distance, a configured criterion or a weighted mixture on the same prediction."
    )
    mask_config: MaskingConfig | None = optional_field(
        "Mask the task input once or make a fresh local mask."
    )
    teacher_config: TeacherConfig | None = optional_field(
        "Reference weights, visible fraction and target gradient policy."
    )
    predictor_config: PredictorConfig | None = optional_field(
        "Optional learned map from a source vector to the target space."
    )
    frequency: FrequencyOptions | None = optional_field(
        "Eligible events to supervise. Default EVERY."
    )
    interval: int | None = optional_field(
        "Positive period in committed events for INTERVAL."
    )
    steps: tuple[int, ...] | None = optional_field(
        "Distinct one-based committed events for SELECTED."
    )
    random_probability: float | None = optional_field(
        "Probability for RANDOM event selection. Default 0.5."
    )
    reduction: ReductionOptions | None = optional_field(
        "Per-example event reduction. Default MEAN."
    )
    event_weights: tuple[float, ...] | None = optional_field(
        "Nonnegative event coefficients for WEIGHTED_MEAN."
    )
    normalize_flag: bool | None = optional_field(
        "Normalize each selected embedding before computing the distance."
    )
    diagnostics_flag: bool | None = optional_field(
        "Collect detached measurements for this objective. Default False."
    )

    @classmethod
    def resolve_many(
        cls,
        configs: tuple[SupervisionConfig, ...]
        | list[SupervisionConfig]
        | SupervisionGroupConfig
        | None = None,
        *,
        option: SupervisionOptions | None = None,
        weight: float | None = None,
        loss: SupervisionLossOptions | LossConfig | None = None,
        location: str = "supervision",
        shorthand_scope: MaskingScopeOptions = MaskingScopeOptions.INPUT,
    ) -> tuple[SupervisionConfig, ...]:
        cls.VALIDATOR.validate_selection(configs, option, weight, loss, location)
        if isinstance(configs, SupervisionGroupConfig):
            configs = configs.configs
        if configs is None:
            if option is None:
                return ()
            configs = (
                SupervisionConfig(
                    option=option,
                    weight=weight,
                    loss=loss,
                    mask_config=MaskingConfig(scope=shorthand_scope),
                ),
            )
        return tuple(
            template.resolved(location=f"{location}[{index}]")
            for index, template in enumerate(configs)
        )

    def resolved(
        self, overrides: ConfigBase | None = None, *, location: str = "supervision"
    ) -> SupervisionConfig:
        """Bind an independent copy. Omitted values inherit, including whole child templates."""
        self.VALIDATOR.validate_overrides(self, overrides, location)
        option = self.option
        if isinstance(overrides, SupervisionConfig) and overrides.option is not None:
            option = overrides.option
        self.VALIDATOR.validate_type(option, SupervisionOptions, f"{location}.option")
        assert option is not None
        owner = type(self) if self.OPTION is not None else _CONFIG_TYPES[option]
        arguments = {
            setting.name: deepcopy(value)
            for source in (self, overrides)
            if source is not None
            for setting in fields(source)
            if setting.init and setting.name != "option"
            if (value := getattr(source, setting.name)) is not None
        }
        # Workbench JSON may supply ordinary arrays instead of tagged tuples.
        for name in ("prediction_horizons", "future_weights", "steps", "event_weights"):
            if isinstance(items := arguments.get(name), list):
                arguments[name] = tuple(cast(list[object], items))
        config = owner(**arguments)
        location = f"{location}.{option.name}"
        config.VALIDATOR.validate_children(config, location)
        config._resolve_defaults(location)
        config.VALIDATOR.validate(config, location=location)
        return config

    def _resolve_defaults(self, location: str) -> None:
        self._resolve_variant()
        if self.path is None:
            self.path = "*"
        if self.weight is None:
            self.weight = 0.1
        if self.frequency is None:
            self.frequency = FrequencyOptions.EVERY
        if (
            self.frequency is FrequencyOptions.RANDOM
            and self.random_probability is None
        ):
            self.random_probability = 0.5
        if self.reduction is None:
            self.reduction = ReductionOptions.MEAN
        if self.diagnostics_flag is None:
            self.diagnostics_flag = False
        if self.normalize_flag is None:
            self.normalize_flag = False
        self.mask_config = (self.mask_config or MaskingConfig()).resolved(
            location=f"{location}.mask_config"
        )
        self.teacher_config = (self.teacher_config or TeacherConfig()).resolved(
            location=f"{location}.teacher_config"
        )
        self.predictor_config = (self.predictor_config or PredictorConfig()).resolved(
            self.DEFAULT_PREDICTOR, location=f"{location}.predictor_config"
        )
        self.loss = LossConfig.resolve(
            self.loss, self._default_loss(), location=f"{location}.loss"
        )

    def _default_loss(self) -> SupervisionLossOptions:
        return self.DEFAULT_LOSS

    def _resolve_variant(self) -> None:
        """Apply objective-specific defaults only to the new copy."""

    def _registry_owner(self) -> type[Supervision]:
        self.VALIDATOR.validate_type(
            self.option, SupervisionOptions, "supervision.option"
        )
        assert self.option is not None
        return cast("type[Supervision]", _CONFIG_TYPES[self.option]().registry_owner())

    def build(self, overrides: ConfigBase | None = None) -> Supervision:
        config = self.resolved(overrides)
        return config.registry_owner()(config)

    def update(self, other: ConfigBase) -> Self:
        self.VALIDATOR.validate_overrides(self, other, "supervision")
        super().update(other)
        return self


@dataclass(kw_only=True)
class _ConcreteSupervisionConfig(SupervisionConfig):
    option: SupervisionOptions | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.option = self.OPTION
        super().__post_init__()

    def __setattr__(self, name: str, value: object) -> None:
        if name == "option":
            self.VALIDATOR.validate_assignment(value, self.OPTION)
        super().__setattr__(name, value)


@dataclass(kw_only=True)
class TemporalSupervisionConfig(_ConcreteSupervisionConfig):
    DEFAULT_TARGET: ClassVar[TargetOptions] = TargetOptions.FUTURE

    target: TargetOptions | None = optional_field(
        "Rule for choosing eligible target events."
    )
    prediction_horizons: tuple[int, ...] | None = optional_field(
        "Distinct positive offsets from a source in committed answer units. Default (1,)."
    )
    last_k: int | None = optional_field(
        "Number of later events averaged for LAST_K_AVERAGE."
    )
    future_weights: tuple[float, ...] | None = optional_field(
        "One nonnegative weight per offset for WEIGHTED_FUTURE."
    )
    clean_target_flag: bool | None = optional_field(
        "Use the paired clean trajectory for targets."
    )

    def _resolve_variant(self) -> None:
        if self.target is None:
            self.target = self.DEFAULT_TARGET
        if self.clean_target_flag is None:
            self.clean_target_flag = self.target is TargetOptions.CURRENT
        if self.prediction_horizons is None:
            if self.target in (TargetOptions.NEXT, TargetOptions.FUTURE):
                self.prediction_horizons = (1,)
            elif (
                self.target is TargetOptions.WEIGHTED_FUTURE
                and self.future_weights is not None
            ):
                self.prediction_horizons = tuple(range(1, len(self.future_weights) + 1))


@dataclass(kw_only=True)
class PairSupervisionConfig(_ConcreteSupervisionConfig):
    max_pairs: int | None = optional_field(
        "Positive limit on sampled relationships per example. Default 256."
    )

    def _resolve_variant(self) -> None:
        if self.max_pairs is None:
            self.max_pairs = 256


@dataclass(kw_only=True)
class EmbeddingReconstructionSupervisionConfig(_ConcreteSupervisionConfig):
    VALIDATOR = EmbeddingReconstructionConfigValidator
    OPTION = SupervisionOptions.EMBEDDING_RECONSTRUCTION

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.embedding_reconstruction import (
            EmbeddingReconstructionSupervision,
        )

        return EmbeddingReconstructionSupervision


@dataclass(kw_only=True)
class ClassificationConsistencySupervisionConfig(TemporalSupervisionConfig):
    VALIDATOR = ClassificationConsistencyConfigValidator
    OPTION = SupervisionOptions.CLASSIFICATION_CONSISTENCY
    DEFAULT_TARGET = TargetOptions.CURRENT

    def _default_loss(self) -> SupervisionLossOptions:
        if self.target is TargetOptions.LABELS:
            return SupervisionLossOptions.CROSS_ENTROPY
        return SupervisionLossOptions.KL_DIVERGENCE

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.classification_consistency import (
            ClassificationConsistencySupervision,
        )

        return ClassificationConsistencySupervision


@dataclass(kw_only=True)
class RelationalDistillationSupervisionConfig(PairSupervisionConfig):
    VALIDATOR = RelationalDistillationConfigValidator
    OPTION = SupervisionOptions.RELATIONAL_DISTILLATION
    relation: RelationOptions | None = optional_field(
        "DISTANCE, COSINE (default) or ANGLE between aligned tokens."
    )

    def _resolve_variant(self) -> None:
        super()._resolve_variant()
        if self.relation is None:
            self.relation = RelationOptions.COSINE

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.relational_distillation import (
            RelationalDistillationSupervision,
        )

        return RelationalDistillationSupervision


@dataclass(kw_only=True)
class FuturePredictionSupervisionConfig(TemporalSupervisionConfig):
    VALIDATOR = FuturePredictionConfigValidator
    OPTION = SupervisionOptions.FUTURE_PREDICTION
    DEFAULT_PREDICTOR = PredictorOptions.LINEAR

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.future_prediction import (
            FuturePredictionSupervision,
        )

        return FuturePredictionSupervision


@dataclass(kw_only=True)
class DifficultyPredictionSupervisionConfig(PairSupervisionConfig):
    VALIDATOR = DifficultyPredictionConfigValidator
    OPTION = SupervisionOptions.DIFFICULTY_PREDICTION
    DEFAULT_LOSS = SupervisionLossOptions.MARGIN_RANKING

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.difficulty_prediction import (
            DifficultyPredictionSupervision,
        )

        return DifficultyPredictionSupervision


@dataclass(kw_only=True)
class CompressionDistillationSupervisionConfig(_ConcreteSupervisionConfig):
    VALIDATOR = CompressionDistillationConfigValidator
    OPTION = SupervisionOptions.COMPRESSION_DISTILLATION

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.compression_distillation import (
            CompressionDistillationSupervision,
        )

        return CompressionDistillationSupervision


@dataclass(kw_only=True)
class JacobianMatchingSupervisionConfig(_ConcreteSupervisionConfig):
    VALIDATOR = JacobianMatchingConfigValidator
    OPTION = SupervisionOptions.JACOBIAN_MATCHING
    DEFAULT_LOSS = SupervisionLossOptions.MSE
    epsilon: float | None = optional_field(
        "Positive finite difference step for the visible perturbation. Default 0.001."
    )

    def _resolve_variant(self) -> None:
        if self.epsilon is None:
            self.epsilon = 0.001

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.jacobian_matching import (
            JacobianMatchingSupervision,
        )

        return JacobianMatchingSupervision


@dataclass(kw_only=True)
class ImprovementPredictionSupervisionConfig(TemporalSupervisionConfig):
    VALIDATOR = ImprovementPredictionConfigValidator
    OPTION = SupervisionOptions.IMPROVEMENT_PREDICTION
    DEFAULT_TARGET = TargetOptions.NEXT

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.improvement_prediction import (
            ImprovementPredictionSupervision,
        )

        return ImprovementPredictionSupervision


@dataclass(kw_only=True)
class NeuronCooperationSupervisionConfig(_ConcreteSupervisionConfig):
    VALIDATOR = NeuronCooperationConfigValidator
    OPTION = SupervisionOptions.NEURON_COOPERATION
    DEFAULT_LOSS = SupervisionLossOptions.CROSS_ENTROPY

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.neuron_cooperation import (
            NeuronCooperationSupervision,
        )

        return NeuronCooperationSupervision


@dataclass(kw_only=True)
class AuxiliaryTaskDiscoverySupervisionConfig(_ConcreteSupervisionConfig):
    VALIDATOR = AuxiliaryTaskDiscoveryConfigValidator
    OPTION = SupervisionOptions.AUXILIARY_TASK_DISCOVERY
    DEFAULT_LOSS = SupervisionLossOptions.CROSS_ENTROPY
    meta_step: float | None = optional_field(
        "Positive learning rate for the virtual support update. Default 0.01."
    )

    def _resolve_variant(self) -> None:
        if self.meta_step is None:
            self.meta_step = 0.01

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.auxiliary_task_discovery import (
            AuxiliaryTaskDiscoverySupervision,
        )

        return AuxiliaryTaskDiscoverySupervision


@dataclass(kw_only=True)
class SimilarityPreservingRoutingSupervisionConfig(PairSupervisionConfig):
    VALIDATOR = SimilarityPreservingRoutingConfigValidator
    OPTION = SupervisionOptions.SIMILARITY_PRESERVING_ROUTING
    DEFAULT_LOSS = SupervisionLossOptions.MSE

    def _registry_owner(self) -> type[Supervision]:
        from emperor.supervision._variants.similarity_preserving_routing import (
            SimilarityPreservingRoutingSupervision,
        )

        return SimilarityPreservingRoutingSupervision


_CONFIG_TYPES = {
    config.OPTION: config
    for config in (
        EmbeddingReconstructionSupervisionConfig,
        ClassificationConsistencySupervisionConfig,
        RelationalDistillationSupervisionConfig,
        FuturePredictionSupervisionConfig,
        DifficultyPredictionSupervisionConfig,
        CompressionDistillationSupervisionConfig,
        JacobianMatchingSupervisionConfig,
        ImprovementPredictionSupervisionConfig,
        NeuronCooperationSupervisionConfig,
        AuxiliaryTaskDiscoverySupervisionConfig,
        SimilarityPreservingRoutingSupervisionConfig,
    )
}
