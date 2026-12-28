"""Invalid objectives must fail while still parameter-free templates."""

from copy import deepcopy
from typing import Any

import pytest
import torch

from emperor.config import ConfigBase
from emperor.supervision import (
    AuxiliaryTaskDiscoverySupervisionConfig,
    ClassificationConsistencySupervisionConfig,
    CompressionDistillationSupervisionConfig,
    DifficultyPredictionSupervisionConfig,
    EmbeddingReconstructionSupervisionConfig,
    FrequencyOptions,
    FuturePredictionSupervisionConfig,
    GradientOptions,
    ImprovementPredictionSupervisionConfig,
    JacobianMatchingSupervisionConfig,
    LossConfig,
    MaskingConfig,
    MaskingOptions,
    MaskingScopeOptions,
    PredictorConfig,
    PredictorOptions,
    ReductionOptions,
    RelationalDistillationSupervisionConfig,
    RelationOptions,
    SupervisionConfig,
    SupervisionLossOptions,
    SupervisionOptions,
    TargetOptions,
    TeacherConfig,
    TeacherOptions,
)


@pytest.mark.parametrize(
    "settings, field",
    [
        (dict(weight=0.1), "option"),
        (dict(loss=SupervisionLossOptions.MSE), "option"),
        (dict(configs=[], option=SupervisionOptions.FUTURE_PREDICTION), "conflict"),
        (
            dict(configs=[EmbeddingReconstructionSupervisionConfig()], weight=0),
            "conflict",
        ),
        (dict(option="EMBEDDING_RECONSTRUCTION"), "SupervisionOptions"),
        (dict(configs=[None]), "SupervisionConfig"),
        (dict(configs=SupervisionConfig()), "configs"),
    ],
)
def test_model_package_resolution_rejects_malformed_and_conflicting_forms(
    settings: dict[str, Any], field: str
):
    with pytest.raises((ValueError, TypeError), match=f"recurrent.*{field}"):
        SupervisionConfig.resolve_many(location="recurrent", **settings)


@pytest.mark.parametrize(
    "overrides, error, message",
    [
        (MaskingConfig(), TypeError, "overrides require"),
        (
            FuturePredictionSupervisionConfig(prediction_horizons=(1, 4)),
            ValueError,
            "concrete option fields",
        ),
    ],
)
def test_generic_template_rejects_lossy_overrides(
    overrides: ConfigBase, error: type[Exception], message: str
):
    template = SupervisionConfig(weight=0.25)
    original = deepcopy(template)
    with pytest.raises(error, match=message):
        template.resolved(overrides)
    with pytest.raises(error, match=message):
        template.update(overrides)
    assert template == original


@pytest.mark.parametrize(
    "settings, field",
    [
        (dict(weight=-1), "weight"),
        (dict(weight=float("inf")), "weight"),
        (dict(weight=10**400), "weight"),
        (dict(weight=True), "weight"),
        (dict(diagnostics_flag=1), "diagnostics_flag"),
        (dict(normalize_flag="True"), "normalize_flag"),
        (dict(path=" "), "path"),
        (dict(input_dim=True), "input_dim"),
        (dict(input_dim=1, normalize_flag=True), "normalize_flag"),
        (dict(num_classes=0), "num_classes"),
        (dict(loss=SupervisionLossOptions.KL_DIVERGENCE), "loss"),
        (dict(frequency=FrequencyOptions.INTERVAL), "interval"),
        (dict(frequency=FrequencyOptions.SELECTED, steps=(2, 2)), "steps"),
        (dict(frequency=FrequencyOptions.SELECTED, steps=(True,)), "steps"),
        (dict(steps=(1,)), "steps"),
        (dict(random_probability=0.5), "random_probability"),
        (
            dict(frequency=FrequencyOptions.RANDOM, random_probability=0.0),
            "random_probability",
        ),
        (
            dict(frequency=FrequencyOptions.RANDOM, random_probability=1.1),
            "random_probability",
        ),
        (dict(interval=3), "interval"),
        (dict(reduction=ReductionOptions.WEIGHTED_MEAN), "event_weights"),
        (
            dict(reduction=ReductionOptions.WEIGHTED_MEAN, event_weights=(0, 0)),
            "event_weights",
        ),
        (dict(event_weights=(1, 2)), "event_weights"),
        (dict(mask_config="local"), "mask_config"),
        (
            dict(
                mask_config=MaskingConfig(
                    scope=MaskingScopeOptions.LOCAL, option=MaskingOptions.SPATIAL
                )
            ),
            "SPATIAL",
        ),
        (dict(mask_config=MaskingConfig(ratio=1.01)), "ratio"),
        (dict(mask_config=MaskingConfig(ratio=0.25)), "spatial ratio"),
        (dict(teacher_config=TeacherConfig(ema_decay=0.9)), "ema_decay"),
        (
            dict(
                teacher_config=TeacherConfig(option=TeacherOptions.EMA, ema_decay=1.0)
            ),
            "ema_decay",
        ),
        (
            dict(
                teacher_config=TeacherConfig(
                    option=TeacherOptions.EMA, gradient=GradientOptions.BOTH
                )
            ),
            "BOTH",
        ),
        (dict(teacher_config=TeacherConfig(mask_fraction=-0.1)), "mask_fraction"),
        (
            dict(
                teacher_config=TeacherConfig(option=TeacherOptions.EMA),
                mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL),
            ),
            "LOCAL",
        ),
        (
            dict(
                predictor_config=PredictorConfig(
                    option=PredictorOptions.LINEAR, hidden_dim=3
                )
            ),
            "hidden_dim",
        ),
        (
            dict(
                predictor_config=PredictorConfig(
                    option=PredictorOptions.MLP, hidden_dim=False
                )
            ),
            "hidden_dim",
        ),
    ],
)
def test_shared_rules_identify_location_objective_and_field(
    settings: dict[str, Any], field: str
):
    template = EmbeddingReconstructionSupervisionConfig(**settings)
    original = deepcopy(template)
    rng = torch.random.get_rng_state()
    with pytest.raises(
        (ValueError, TypeError), match=f"stack.*EMBEDDING_RECONSTRUCTION.*{field}"
    ):
        SupervisionConfig.resolve_many([template], location="stack")
    assert torch.equal(rng, torch.random.get_rng_state())
    assert template == original


@pytest.mark.parametrize(
    "template, field",
    [
        (
            FuturePredictionSupervisionConfig(prediction_horizons=()),
            "prediction_horizons",
        ),
        (
            FuturePredictionSupervisionConfig(prediction_horizons=(1, 0)),
            "prediction_horizons",
        ),
        (
            FuturePredictionSupervisionConfig(prediction_horizons=(1, 1)),
            "prediction_horizons",
        ),
        (FuturePredictionSupervisionConfig(target=TargetOptions.LABELS), "target"),
        (
            FuturePredictionSupervisionConfig(
                target=TargetOptions.NEXT, prediction_horizons=(4,)
            ),
            "prediction_horizons",
        ),
        (FuturePredictionSupervisionConfig(last_k=1), "last_k"),
        (FuturePredictionSupervisionConfig(future_weights=(1,)), "future_weights"),
        (
            FuturePredictionSupervisionConfig(
                teacher_config=TeacherConfig(option=TeacherOptions.EMA)
            ),
            "clean_target_flag",
        ),
        (
            ImprovementPredictionSupervisionConfig(clean_target_flag=True),
            "clean_target_flag",
        ),
        (
            ClassificationConsistencySupervisionConfig(clean_target_flag=False),
            "self-target",
        ),
        (
            ClassificationConsistencySupervisionConfig(
                target=TargetOptions.LABELS,
                teacher_config=TeacherConfig(gradient=GradientOptions.BOTH),
            ),
            "teacher_config",
        ),
        (
            ClassificationConsistencySupervisionConfig(normalize_flag=True),
            "normalize_flag",
        ),
        (
            CompressionDistillationSupervisionConfig(
                teacher_config=TeacherConfig(mask_fraction=0.5)
            ),
            "mask_fraction",
        ),
        (AuxiliaryTaskDiscoverySupervisionConfig(meta_step=0.0), "meta_step"),
        (
            DifficultyPredictionSupervisionConfig(
                mask_config=MaskingConfig(option=MaskingOptions.SPAN)
            ),
            "own mask",
        ),
        (
            FuturePredictionSupervisionConfig(target=TargetOptions.LAST_K_AVERAGE),
            "last_k",
        ),
        (
            FuturePredictionSupervisionConfig(
                target=TargetOptions.FINAL, prediction_horizons=(1,)
            ),
            "prediction_horizons",
        ),
        (
            FuturePredictionSupervisionConfig(
                target=TargetOptions.WEIGHTED_FUTURE,
                prediction_horizons=(1, 4),
                future_weights=(1,),
            ),
            "future_weights",
        ),
        (FuturePredictionSupervisionConfig(path="a", target_path="a"), "target_path"),
        (
            FuturePredictionSupervisionConfig(
                path="a", target_path="b", prediction_horizons=(2,)
            ),
            "target_path",
        ),
        (
            FuturePredictionSupervisionConfig(
                mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)
            ),
            "LOCAL",
        ),
        (
            ClassificationConsistencySupervisionConfig(
                target=TargetOptions.LABELS, loss=SupervisionLossOptions.KL_DIVERGENCE
            ),
            "loss",
        ),
        (
            ClassificationConsistencySupervisionConfig(
                target=TargetOptions.NEXT,
                mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL),
            ),
            "LOCAL",
        ),
        (RelationalDistillationSupervisionConfig(max_pairs=0), "max_pairs"),
        (
            RelationalDistillationSupervisionConfig(
                relation=RelationOptions.DISTANCE, max_pairs=1
            ),
            "max_pairs",
        ),
        (
            DifficultyPredictionSupervisionConfig(
                loss=SupervisionLossOptions.MSE, max_pairs=7
            ),
            "max_pairs",
        ),
        (
            AuxiliaryTaskDiscoverySupervisionConfig(
                loss=LossConfig(
                    terms=(
                        LossConfig(
                            option=SupervisionLossOptions.CROSS_ENTROPY, weight=0.5
                        ),
                    )
                )
            ),
            "loss",
        ),
        (
            RelationalDistillationSupervisionConfig(loss=SupervisionLossOptions.COSINE),
            "loss",
        ),
        (
            DifficultyPredictionSupervisionConfig(
                predictor_config=PredictorConfig(option=PredictorOptions.LINEAR)
            ),
            "predictor_config",
        ),
        (JacobianMatchingSupervisionConfig(epsilon=0), "epsilon"),
        (
            JacobianMatchingSupervisionConfig(
                mask_config=MaskingConfig(option=MaskingOptions.TOKENS)
            ),
            "fixed task input mask",
        ),
    ],
)
def test_variant_settings_fail_before_build_or_rng_use(
    template: SupervisionConfig, field: str
):
    before = torch.random.get_rng_state()
    with pytest.raises((TypeError, ValueError), match=field):
        template.build(SupervisionConfig(input_dim=5, num_classes=3))
    assert torch.equal(before, torch.random.get_rng_state())
