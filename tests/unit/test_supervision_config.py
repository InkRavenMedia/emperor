"""Supervision templates, shorthand resolution and JSON round trips."""

import json
from copy import deepcopy
from dataclasses import fields
from types import ModuleType

import pytest
import torch

from emperor import supervision
from emperor.supervision import (
    ClassificationConsistencySupervisionConfig,
    DifficultyPredictionSupervisionConfig,
    EmbeddingReconstructionSupervisionConfig,
    FrequencyOptions,
    FuturePredictionSupervisionConfig,
    GradientOptions,
    LossConfig,
    MaskingConfig,
    MaskingOptions,
    MaskingScopeOptions,
    PredictorConfig,
    PredictorOptions,
    ReductionOptions,
    SupervisionConfig,
    SupervisionGroupConfig,
    SupervisionLossOptions,
    SupervisionOptions,
    TargetOptions,
    TeacherConfig,
    TeacherOptions,
)
from model_runtime.packages.configuration import (
    parse_config_value,
    serialize_config_value,
)


@pytest.mark.parametrize("option", tuple(SupervisionOptions))
def test_typed_and_shorthand_configs_resolve_to_the_same_concrete_objective(
    option: SupervisionOptions,
):
    name = option.name.title().replace("_", "")
    config_type = getattr(supervision, f"{name}SupervisionConfig")
    template = config_type(weight=0.052)
    original = deepcopy(template)
    (direct,) = SupervisionConfig.resolve_many([template])
    (shorthand,) = SupervisionConfig.resolve_many(option=option, weight=0.052)
    assert type(direct) is type(shorthand) is config_type
    assert direct.option is option
    assert "option" not in {field.name for field in fields(template) if field.init}
    assert direct == shorthand == direct.resolved()
    assert direct.input_dim is direct.num_classes is None
    assert direct.path == "*"
    assert direct.frequency is FrequencyOptions.EVERY
    assert direct.reduction is ReductionOptions.MEAN
    assert direct.mask_config is not None
    assert direct.mask_config.option is MaskingOptions.SPATIAL
    assert direct.mask_config.scope is MaskingScopeOptions.INPUT
    assert direct.mask_config.ratio is None
    assert direct.teacher_config is not None
    assert direct.teacher_config.option is TeacherOptions.SHARED
    assert direct.teacher_config.gradient is GradientOptions.STUDENT
    assert isinstance(direct.loss, LossConfig)
    assert template == original


@pytest.mark.parametrize("option", tuple(SupervisionOptions))
def test_generic_template_registry_matches_the_selected_implementation(
    option: SupervisionOptions,
):
    template = SupervisionConfig(option=option, input_dim=4, num_classes=3)
    owner = template.registry_owner()
    model = template.build()
    assert type(model) is owner
    assert model.cfg.option is option
    assert model.cfg is not template
    assert model.cfg.registry_owner() is owner
    assert template.loss is None


def test_generic_override_selects_owner_and_inherits_unset_fields():
    template = SupervisionConfig(weight=0.25, frequency=FrequencyOptions.RANDOM)
    overrides = SupervisionConfig(option=SupervisionOptions.FUTURE_PREDICTION)
    config = template.resolved(overrides)
    assert isinstance(config, FuturePredictionSupervisionConfig)
    assert config.weight == 0.25
    assert config.random_probability == 0.5
    assert template.option is template.random_probability is None
    assert overrides.frequency is overrides.weight is None


def _decode_group(raw: str) -> SupervisionGroupConfig:
    key = "RECURRENT_SUPERVISION_CONFIGS"
    source = ModuleType("test_supervision_schema")
    source.__annotations__ = {key: SupervisionGroupConfig | None}
    vars(source)["_CONFIG_OBJECT_TYPES"] = {
        key: {name: getattr(supervision, name) for name in supervision.__all__}
    }
    group = parse_config_value(source, key, raw)
    assert isinstance(group, SupervisionGroupConfig)
    return group


def test_json_arrays_resolve_to_independent_immutable_schedules():
    template = _decode_group(
        json.dumps(
            {
                "type": "SupervisionGroupConfig",
                "configs": [
                    {
                        "type": "FuturePredictionSupervisionConfig",
                        "target": "TargetOptions.WEIGHTED_FUTURE",
                        "prediction_horizons": [1, 4],
                        "future_weights": [0.0, 1.0],
                        "frequency": "FrequencyOptions.SELECTED",
                        "steps": [1, 3],
                        "reduction": "ReductionOptions.WEIGHTED_MEAN",
                        "event_weights": [1, 0, 2],
                    }
                ],
            }
        )
    )
    original = deepcopy(template)
    (config,) = SupervisionConfig.resolve_many(template)
    assert isinstance(config, FuturePredictionSupervisionConfig)
    assert config.prediction_horizons == (1, 4)
    assert config.future_weights == (0.0, 1.0)
    assert config.steps == (1, 3)
    assert config.event_weights == (1, 0, 2)
    assert original == template


def test_absent_settings_and_per_level_defaults_are_independent():
    assert SupervisionConfig.resolve_many() == ()
    assert SupervisionConfig.resolve_many([]) == ()
    template = EmbeddingReconstructionSupervisionConfig()
    first, second = SupervisionConfig.resolve_many((template, template))
    assert first.weight == 0.1
    assert isinstance(first.loss, LossConfig)
    assert first.loss.options == (SupervisionLossOptions.SMOOTH_L1,)
    assert first.predictor_config is not None
    assert first.predictor_config.option is PredictorOptions.DIRECT
    assert first.teacher_config is not None and first.mask_config is not None
    first.teacher_config.gradient = GradientOptions.BOTH
    first.mask_config.ratio = 0.0
    first.loss.option = SupervisionLossOptions.COSINE
    assert second == template.resolved()
    assert first != second
    assert template.mask_config is template.loss is template.teacher_config is None


def test_overrides_replace_whole_nested_settings_and_preserve_explicit_false_and_zero():
    template = EmbeddingReconstructionSupervisionConfig(
        weight=0.25,
        diagnostics_flag=True,
        normalize_flag=True,
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=0.4),
        teacher_config=TeacherConfig(gradient=GradientOptions.BOTH),
        predictor_config=PredictorConfig(option=PredictorOptions.MLP, hidden_dim=17),
    )
    override = SupervisionConfig(
        weight=0,
        diagnostics_flag=False,
        normalize_flag=False,
        mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL, ratio=0.0),
        predictor_config=PredictorConfig(option=PredictorOptions.LINEAR),
    )
    before = deepcopy((template, override))
    resolved = template.resolved(override)
    assert resolved.weight == 0
    assert resolved.diagnostics_flag is resolved.normalize_flag is False
    assert resolved.teacher_config is not None
    assert resolved.mask_config is not None
    assert resolved.predictor_config is not None
    assert resolved.teacher_config.gradient is GradientOptions.BOTH
    assert resolved.mask_config.option is MaskingOptions.TOKENS
    assert resolved.mask_config.ratio == 0
    assert resolved.predictor_config.hidden_dim is None
    resolved.predictor_config.option = PredictorOptions.DIRECT
    resolved.teacher_config.gradient = GradientOptions.STUDENT
    assert (template, override) == before


def test_multiple_objectives_and_child_options_round_trip_through_package_codec():
    settings = SupervisionGroupConfig(
        configs=(
            FuturePredictionSupervisionConfig(
                path="encoder.layers.0",
                prediction_horizons=(1, 4),
                frequency=FrequencyOptions.SELECTED,
                steps=(1, 2),
                reduction=ReductionOptions.WEIGHTED_MEAN,
                event_weights=(1.0, 0.5),
                loss=LossConfig(
                    terms=(
                        LossConfig(option=SupervisionLossOptions.COSINE, weight=0.7),
                        LossConfig(option=SupervisionLossOptions.SMOOTH_L1, weight=0.3),
                    )
                ),
                predictor_config=PredictorConfig(
                    option=PredictorOptions.MLP, hidden_dim=13
                ),
            ),
            ClassificationConsistencySupervisionConfig(
                frequency=FrequencyOptions.LAST,
                teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=0.9),
                loss=LossConfig(
                    option=SupervisionLossOptions.KL_DIVERGENCE, temperature=2.0
                ),
            ),
        )
    )
    encoded = serialize_config_value(settings)
    assert isinstance(encoded, str)
    decoded = _decode_group(encoded)
    assert decoded == settings
    first, second = SupervisionConfig.resolve_many(decoded)
    assert isinstance(first, FuturePredictionSupervisionConfig)
    assert first.predictor_config is not None and isinstance(first.loss, LossConfig)
    assert first.prediction_horizons == (1, 4)
    assert first.predictor_config.hidden_dim == 13
    assert first.loss.options == (
        SupervisionLossOptions.COSINE,
        SupervisionLossOptions.SMOOTH_L1,
    )
    assert second.teacher_config is not None and isinstance(second.loss, LossConfig)
    assert second.teacher_config.ema_decay == 0.9
    assert second.loss.temperature == 2.0
    assert SupervisionConfig.resolve_many(decoded) == (first, second)


def test_temporal_and_task_specific_defaults():
    future = FuturePredictionSupervisionConfig().resolved()
    assert isinstance(future, FuturePredictionSupervisionConfig)
    assert future.target is TargetOptions.FUTURE
    assert future.prediction_horizons == (1,)
    assert future.predictor_config is not None
    assert future.predictor_config.option is PredictorOptions.LINEAR
    assert future.clean_target_flag is False
    weighted = FuturePredictionSupervisionConfig(
        target=TargetOptions.WEIGHTED_FUTURE, future_weights=(0.8, 0.2)
    ).resolved()
    assert isinstance(weighted, FuturePredictionSupervisionConfig)
    assert weighted.prediction_horizons == (1, 2)
    consistency = ClassificationConsistencySupervisionConfig().resolved()
    assert isinstance(consistency.loss, LossConfig)
    assert consistency.loss.options == (SupervisionLossOptions.KL_DIVERGENCE,)
    labeled = ClassificationConsistencySupervisionConfig(
        target=TargetOptions.LABELS
    ).resolved()
    assert isinstance(labeled, ClassificationConsistencySupervisionConfig)
    assert isinstance(labeled.loss, LossConfig)
    assert labeled.loss.options == (SupervisionLossOptions.CROSS_ENTROPY,)
    assert labeled.clean_target_flag is False
    difficulty = DifficultyPredictionSupervisionConfig().resolved()
    assert isinstance(difficulty.loss, LossConfig)
    assert difficulty.loss.options == (SupervisionLossOptions.MARGIN_RANKING,)


def test_selection_and_substituted_validator_run_before_allocating_parameters():
    class RejectingValidator(FuturePredictionSupervisionConfig.VALIDATOR):
        @classmethod
        def validate(
            cls, config: SupervisionConfig, *, location: str = "supervision"
        ) -> None:
            super().validate(config, location=location)
            raise ValueError(f"{location}: test policy")

    class CustomFuture(FuturePredictionSupervisionConfig):
        VALIDATOR = RejectingValidator

    rng = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="test policy"):
        CustomFuture(input_dim=5).build()
    assert torch.equal(rng, torch.random.get_rng_state())


def test_concrete_options_cannot_be_reselected_or_lost_in_updates():
    template = FuturePredictionSupervisionConfig(prediction_horizons=(1, 4))
    original = deepcopy(template)
    with pytest.raises(ValueError, match="option"):
        template.option = SupervisionOptions.EMBEDDING_RECONSTRUCTION
    for update in (
        EmbeddingReconstructionSupervisionConfig(weight=0),
        SupervisionConfig(option=SupervisionOptions.NEURON_COOPERATION),
    ):
        with pytest.raises(ValueError, match="option"):
            template.resolved(update)
        with pytest.raises(ValueError, match="option"):
            template.update(update)
    assert template == original
    template.update(FuturePredictionSupervisionConfig(weight=0))
    assert template.weight == 0
    assert template.prediction_horizons == (1, 4)


def test_build_twice_preserves_template_and_registers_independent_predictors():
    template = FuturePredictionSupervisionConfig(
        predictor_config=PredictorConfig(option=PredictorOptions.MLP, hidden_dim=13)
    )
    original = deepcopy(template)
    first = template.build(SupervisionConfig(input_dim=5))
    second = template.build(SupervisionConfig(input_dim=7))
    assert type(first) is type(second) is template.registry_owner()
    assert type(first).__name__ == "FuturePredictionSupervision"
    assert first.cfg.input_dim == 5 and second.cfg.input_dim == 7
    assert first.cfg.predictor_config is not None
    assert second.cfg.predictor_config is not None
    assert (
        first.cfg.predictor_config.hidden_dim
        == second.cfg.predictor_config.hidden_dim
        == 13
    )
    assert {id(p) for p in first.parameters()}.isdisjoint(
        id(p) for p in second.parameters()
    )
    assert list(first.parameters()) and list(second.parameters())
    assert template == original
