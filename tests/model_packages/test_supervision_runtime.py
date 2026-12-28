"""Use real package parsers, schemas and model builders with synthetic inputs."""

import json
from collections.abc import Generator
from contextlib import contextmanager
from copy import deepcopy

import pytest
import torch

from emperor.experiments import ExperimentTask
from emperor.supervision import (
    AuxiliaryTaskDiscoverySupervisionConfig,
    DifficultyPredictionSupervisionConfig,
    EmbeddingReconstructionSupervisionConfig,
    FuturePredictionSupervisionConfig,
    ImprovementPredictionSupervisionConfig,
    LossConfig,
    MaskingConfig,
    MaskingScopeOptions,
    PredictorConfig,
    PredictorOptions,
    SupervisionGroupConfig,
    SupervisionLossOptions,
    SupervisionOptions,
    SupervisionSite,
)
from model_runtime.inspection import (
    InspectionError,
    InspectionRequest,
    configuration_schema,
    validate_configuration,
)
from model_runtime.inspection.preflight import preflight_inspection_configuration
from model_runtime.packages import RuntimeDefaultsError, serialize_config_value
from models._supervision import supervision_settings
from models.catalog import model_package
from tests.model_packages.test_soft_moe_cli import cli_values

VARIANTS = ("linear", "linear_adaptive", "expert_linear", "expert_linear_adaptive")
PACKAGES = tuple(
    f"{family}/{variant}" for family in ("vit", "bert") for variant in VARIANTS
)
TASK = ExperimentTask.IMAGE_CLASSIFICATION_RECONSTRUCTION


@contextmanager
def _cpu_seed(seed: int) -> Generator[None]:
    previous = torch.random.get_rng_state()
    try:
        torch.random.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        yield
    finally:
        torch.random.set_rng_state(previous)


@pytest.mark.parametrize("name", PACKAGES)
def test_runtime_supervision_defaults_schema_and_selection(name: str) -> None:
    package = model_package(name)
    assert package is not None
    fields = {field.key: field for field in configuration_schema(package).fields}
    for site in ("OUTPUT", "BLOCK", "LAYER", "STACK", "RECURRENT", "NEURON"):
        prefix = f"{site}_SUPERVISION"
        for suffix, kind in (
            ("OPTION", "enum"),
            ("WEIGHT", "float"),
            ("LOSS", "enum"),
            ("CONFIGS", "json"),
        ):
            field = fields[f"{prefix}_{suffix}"]
            assert field.default is None and field.nullable
            assert field.value_type == kind
            assert field.section_path == ("Supervision", site.title())
        option = fields[f"{prefix}_OPTION"]
        assert "training" in option.description
        assert "0.1" in fields[f"{prefix}_WEIGHT"].description
        assert "SupervisionGroupConfig" in fields[f"{prefix}_CONFIGS"].description
        assert "criterion" in fields[f"{prefix}_LOSS"].description
        group_rules = {
            condition.key: condition.values
            for condition in fields[f"{prefix}_CONFIGS"].applicable_when
        }
        assert group_rules[option.key] == (None,)
        conditions = {
            condition.key: condition.values for condition in option.applicable_when
        }
        # A nullable selector also evaluates to null when its own site is inactive.
        assert group_rules == conditions | {option.key: (None,)}
        if site == "RECURRENT":
            assert conditions["RECURRENT_FLAG"] == (True,)
            assert "FUTURE_PREDICTION" in option.choices
        if site == "NEURON":
            assert conditions["CLUSTER_FLAG"] == (True,)
        if name.startswith("vit"):
            assert conditions["OBJECTIVE"] == ("RECONSTRUCTION", "BOTH")
        else:
            assert conditions["HIERARCHICAL_EMBEDDING_FLAG"] == (False,)
            assert "CLASSIFICATION_CONSISTENCY" not in option.choices
        for suffix in ("WEIGHT", "LOSS"):
            criteria = {
                condition.key: condition.values
                for condition in fields[f"{prefix}_{suffix}"].applicable_when
            }
            assert criteria[option.key] == option.choices
    assert "LINEAR_SUPERVISION_CONFIGS" in fields
    assert "LINEAR_SUPERVISION_OPTION" not in fields
    assert "FUTURE_PREDICTION" not in fields["OUTPUT_SUPERVISION_OPTION"].choices
    if name.startswith("vit"):
        assert fields["ROUTER_SUPERVISION_OPTION"].choices == (
            "SIMILARITY_PRESERVING_ROUTING",
        )
        assert fields["SLOT_SUPERVISION_OPTION"].choices == (
            "EMBEDDING_RECONSTRUCTION",
            "RELATIONAL_DISTILLATION",
        )
        assert "SLOT_SUPERVISION_CONFIGS" in fields
    else:
        assert "ROUTER_SUPERVISION_OPTION" not in fields
        assert "SLOT_SUPERVISION_CONFIGS" not in fields
    assert package.bind_runtime_defaults().supervision is None


@pytest.mark.parametrize("name", PACKAGES)
def test_cli_shorthand_and_group_json_have_identical_runtime_and_experiment_settings(
    name: str,
) -> None:
    package = model_package(name)
    assert package is not None
    task = ["--experiment-task", TASK.command_name] if name.startswith("vit") else []
    shorthand = cli_values(
        package,
        [
            *task,
            "--output-supervision-option",
            "EMBEDDING_RECONSTRUCTION",
            "--output-supervision-weight",
            "0.025",
            "--output-supervision-loss",
            "COSINE",
        ],
    )
    objective = EmbeddingReconstructionSupervisionConfig(
        weight=0.025, loss=SupervisionLossOptions.COSINE
    )
    group = SupervisionGroupConfig(configs=(objective,))
    serialized = serialize_config_value(group)
    assert isinstance(serialized, str)
    parsed = cli_values(package, [*task, "--output-supervision-configs", serialized])
    assert parsed["output_supervision_configs"] == group
    short_runtime = package.bind_runtime_defaults(shorthand)
    full_runtime = package.bind_runtime_defaults(parsed)
    assert full_runtime.supervision == short_runtime.supervision
    assert short_runtime.supervision.output_supervision_configs == (
        objective.resolved(),
    )
    experiment_task = TASK if task else None
    settings = package.build_configuration(
        experiment_task=experiment_task, config_overrides=shorthand
    )
    direct = package.build_configuration(
        experiment_task=experiment_task,
        config_overrides={"output_supervision_configs": [objective]},
    )
    assert supervision_settings(settings) == short_runtime.supervision.settings()
    assert supervision_settings(direct) == supervision_settings(settings)


def test_native_json_object_and_conflicts_are_checked_by_one_resolver():
    package = model_package("vit/expert_linear_adaptive")
    assert package is not None
    group = SupervisionGroupConfig(
        configs=[
            FuturePredictionSupervisionConfig(prediction_horizons=(1, 4)),
            EmbeddingReconstructionSupervisionConfig(
                weight=0.0, mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)
            ),
        ]
    )
    before = deepcopy(group)
    serialized = serialize_config_value(group)
    assert isinstance(serialized, str)
    values = package.runtime_defaults_spec.parse_overrides(
        {
            "RECURRENT_FLAG": True,
            "RECURRENT_SUPERVISION_CONFIGS": json.loads(serialized),
        }
    )
    assert values["recurrent_supervision_configs"] == group
    runtime = package.bind_runtime_defaults(values)
    first, second = runtime.supervision.recurrent_supervision_configs
    assert first.prediction_horizons == (1, 4)
    assert second.mask_config.scope is MaskingScopeOptions.LOCAL
    assert second.weight == 0
    assert group == before
    with pytest.raises(ValueError, match="recurrent.*conflict"):
        package.build_configuration(
            experiment_task=TASK,
            config_overrides=values
            | {"recurrent_supervision_option": SupervisionOptions.FUTURE_PREDICTION},
        )
    with pytest.raises(ValueError, match="recurrent.*option"):
        package.bind_runtime_defaults({"recurrent_supervision_weight": 0.1})


@pytest.mark.parametrize(
    ("field", "first", "second"),
    [
        ("OPTION", "EMBEDDING_RECONSTRUCTION", "FUTURE_PREDICTION"),
        ("WEIGHT", 0.0, 0.2),
        ("LOSS", "COSINE", "SMOOTH_L1"),
        ("CONFIGS", None, SupervisionGroupConfig(configs=())),
    ],
)
def test_duplicate_supervision_aliases_are_rejected_before_one_wins(
    field: str, first: object, second: object
) -> None:
    package = model_package("vit/linear")
    assert package is not None
    spec = package.runtime_defaults_spec
    key = f"LAYER_SUPERVISION_{field}"
    overrides = {key: first, key.lower(): second}
    for parser in (spec.parse_overrides, spec.serialize_overrides):
        with pytest.raises(RuntimeDefaultsError, match=f"Duplicate override '{key}'"):
            parser(overrides)


def test_cli_documents_supervision_and_rejects_repeated_flags_and_search_axes(
    capsys: pytest.CaptureFixture[str],
) -> None:
    package = model_package("vit/linear")
    assert package is not None
    flag = "--layer-supervision-weight"
    with pytest.raises(SystemExit) as help_result:
        cli_values(package, ["--help"])
    assert help_result.value.code == 0
    assert flag in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli_values(package, [flag, "0.1", flag, "0.2"])
    assert "may only be supplied once" in capsys.readouterr().err
    with pytest.raises(
        ValueError, match="Duplicate search axis 'layer_supervision_weight'"
    ):
        cli_values(
            package,
            [
                "--grid-search",
                "--search-set",
                "LAYER_SUPERVISION_WEIGHT=0.1",
                "--search-set",
                "layer-supervision-weight=0.2",
            ],
        )


@pytest.mark.parametrize(
    ("name", "overrides", "reason"),
    [
        (
            "vit/linear",
            {"RECURRENT_SUPERVISION_OPTION": "FUTURE_PREDICTION"},
            "recurrent_flag",
        ),
        (
            "bert/linear",
            {"NEURON_SUPERVISION_OPTION": "RELATIONAL_DISTILLATION"},
            "cluster_flag",
        ),
        (
            "vit/expert_linear",
            {"SLOT_SUPERVISION_OPTION": "EMBEDDING_RECONSTRUCTION"},
            "compress",
        ),
        (
            "vit/linear",
            {"ROUTER_SUPERVISION_OPTION": "SIMILARITY_PRESERVING_ROUTING"},
            "token router",
        ),
        (
            "vit/linear_adaptive",
            {
                "CLUSTER_FLAG": True,
                "ROUTER_SUPERVISION_OPTION": "SIMILARITY_PRESERVING_ROUTING",
            },
            "token router",
        ),
        (
            "vit/linear_adaptive",
            {"OUTPUT_SUPERVISION_OPTION": "COMPRESSION_DISTILLATION"},
            "compress",
        ),
        (
            "vit/linear",
            {
                "OBJECTIVE": "CLASSIFICATION",
                "OUTPUT_SUPERVISION_OPTION": "EMBEDDING_RECONSTRUCTION",
            },
            "masked reconstruction",
        ),
        (
            "vit/linear",
            {
                "OBJECTIVE": "RECONSTRUCTION",
                "OUTPUT_SUPERVISION_OPTION": "CLASSIFICATION_CONSISTENCY",
            },
            "CLASSIFICATION_CONSISTENCY.*classifier",
        ),
        (
            "vit/linear",
            {
                "OBJECTIVE": "RECONSTRUCTION",
                "OUTPUT_SUPERVISION_OPTION": "AUXILIARY_TASK_DISCOVERY",
            },
            "AUXILIARY_TASK_DISCOVERY.*classifier",
        ),
        (
            "vit/expert_linear_adaptive",
            {
                "OBJECTIVE": "RECONSTRUCTION",
                "RECURRENT_FLAG": True,
                "RECURRENT_SUPERVISION_CONFIGS": {
                    "type": "SupervisionGroupConfig",
                    "configs": [{"type": "ImprovementPredictionSupervisionConfig"}],
                },
            },
            "IMPROVEMENT_PREDICTION.*classifier",
        ),
        (
            "bert/linear",
            {
                "CAUSAL_ATTENTION_MASK_FLAG": True,
                "LAYER_SUPERVISION_OPTION": "EMBEDDING_RECONSTRUCTION",
            },
            "bidirectional",
        ),
    ],
)
def test_inspection_rejects_missing_supervision_inputs_without_building_parameters(
    name: str, overrides: dict[str, object], reason: str
) -> None:
    package = model_package(name)
    assert package is not None
    request = InspectionRequest(
        "baseline",
        overrides,
        experiment_task=TASK.command_name if name.startswith("vit") else None,
    )
    initial = torch.random.get_rng_state()
    with pytest.raises(InspectionError, match=reason):
        validate_configuration(package, request)
    assert torch.equal(initial, torch.random.get_rng_state())


@pytest.mark.parametrize("name", PACKAGES)
def test_inspection_finds_real_nested_recurrent_and_neuron_sites(name: str) -> None:
    package = model_package(name)
    assert package is not None
    overrides = {
        "CLUSTER_FLAG": True,
        "RECURRENT_FLAG": True,
        "NEURON_SUPERVISION_OPTION": "RELATIONAL_DISTILLATION",
        "RECURRENT_SUPERVISION_OPTION": "EMBEDDING_RECONSTRUCTION",
    }
    if name.startswith("vit/expert_"):
        overrides["ROUTER_SUPERVISION_OPTION"] = "SIMILARITY_PRESERVING_ROUTING"
    request = InspectionRequest(
        "baseline",
        overrides,
        experiment_task=TASK.command_name if name.startswith("vit") else None,
    )
    validate_configuration(package, request)


def test_inspection_accepts_reconstruction_only_and_a_layer_owned_compressor() -> None:
    package = model_package("vit/linear")
    assert package is not None
    overrides = {
        "OBJECTIVE": "RECONSTRUCTION",
        "LAYER_COMPRESSION_OPTION": "SOFT_SLOT",
        "LAYER_COMPRESSION_SLOTS": 8,
        "SLOT_SUPERVISION_OPTION": "EMBEDDING_RECONSTRUCTION",
        "OUTPUT_SUPERVISION_OPTION": "COMPRESSION_DISTILLATION",
    }
    validate_configuration(
        package,
        InspectionRequest("baseline", overrides, experiment_task=TASK.command_name),
    )


@pytest.mark.parametrize("site", ["OUTPUT", "COMPRESSION"])
def test_inspection_limits_nested_supervision_predictors_before_construction(
    site: str,
) -> None:
    package = model_package("vit/linear")
    assert package is not None
    limit = package.inspection_construction_limits.maximum_hidden_dimension
    overrides = {
        f"{site}_SUPERVISION_CONFIGS": {
            "type": "SupervisionGroupConfig",
            "configs": [
                {
                    "type": "EmbeddingReconstructionSupervisionConfig",
                    "predictor_config": {
                        "type": "PredictorConfig",
                        "option": "PredictorOptions.MLP",
                        "hidden_dim": limit + 1,
                    },
                }
            ],
        }
    }
    with pytest.raises(InspectionError, match="Supervision field 'hidden_dim'"):
        validate_configuration(
            package,
            InspectionRequest("baseline", overrides, experiment_task=TASK.command_name),
        )


def test_inspection_charges_each_supervision_head_once_across_recurrences() -> None:
    package = model_package("vit/linear")
    assert package is not None
    preset = package.default_preset
    base = dict(
        hidden_dim=8,
        stack_num_layers=1,
        attn_num_heads=2,
        recurrent_flag=True,
        recurrent_max_steps=3,
        recurrent_initial_iterations=3,
        recurrent_no_gradient_transition_count=0,
    )
    guided = base | {
        "output_supervision_configs": SupervisionGroupConfig(
            configs=(
                EmbeddingReconstructionSupervisionConfig(
                    predictor_config=PredictorConfig(
                        option=PredictorOptions.MLP, hidden_dim=11
                    )
                ),
                DifficultyPredictionSupervisionConfig(),
                AuxiliaryTaskDiscoverySupervisionConfig(),
            )
        ),
        "recurrent_supervision_configs": SupervisionGroupConfig(
            configs=(
                EmbeddingReconstructionSupervisionConfig(
                    predictor_config=PredictorConfig(option=PredictorOptions.RESIDUAL)
                ),
                ImprovementPredictionSupervisionConfig(),
            )
        ),
    }
    plain = package.build_configuration(experiment_task=TASK, config_overrides=base)
    config = package.build_configuration(experiment_task=TASK, config_overrides=guided)
    before = preflight_inspection_configuration(
        package, base, preset, effective_configuration=plain
    )
    after = preflight_inspection_configuration(
        package, guided, preset, effective_configuration=config
    )
    with _cpu_seed(33):
        model = package.build_model(config)
    cost = sum(
        p.numel() for name, p in model.named_parameters() if "supervision." in name
    )
    assert after - before == cost > 0


def test_slot_shorthand_uses_local_mask_and_typed_sites_require_explicit_alignment():
    package = model_package("vit/linear")
    assert package is not None
    values = cli_values(
        package,
        [
            "--experiment-task",
            TASK.command_name,
            "--slot-supervision-option",
            "EMBEDDING_RECONSTRUCTION",
            "--slot-supervision-weight",
            "0.05",
        ],
    )
    objective = EmbeddingReconstructionSupervisionConfig(
        weight=0.05, mask_config=MaskingConfig(scope=MaskingScopeOptions.LOCAL)
    )
    runtime = package.bind_runtime_defaults(values)
    assert runtime.supervision.slot_supervision_configs == (objective.resolved(),)
    unnamed = SupervisionGroupConfig(
        configs=(EmbeddingReconstructionSupervisionConfig(),)
    )
    with pytest.raises(ValueError, match="slot.*LOCAL"):
        package.bind_runtime_defaults({"slot_supervision_configs": unnamed})
    with pytest.raises(ValueError, match="linear.*path"):
        package.bind_runtime_defaults({"linear_supervision_configs": unnamed})


def test_native_json_arrays_in_inspection_and_cli_bind_a_real_temporal_predictor():
    package = model_package("vit/linear")
    assert package is not None
    group = {
        "type": "SupervisionGroupConfig",
        "configs": [
            {
                "type": "FuturePredictionSupervisionConfig",
                "prediction_horizons": [1, 4],
                "frequency": "FrequencyOptions.SELECTED",
                "steps": [1],
                "loss": {
                    "type": "LossConfig",
                    "terms": [
                        {
                            "type": "LossConfig",
                            "option": "SupervisionLossOptions.COSINE",
                            "weight": 0.7,
                        },
                        {
                            "type": "LossConfig",
                            "option": "SupervisionLossOptions.SMOOTH_L1",
                            "weight": 0.3,
                        },
                    ],
                },
                "weight": 0.05,
            },
            {"type": "EmbeddingReconstructionSupervisionConfig", "weight": 0.02},
        ],
    }
    before = deepcopy(group)
    parsed = cli_values(
        package,
        [
            "--experiment-task",
            TASK.command_name,
            "--recurrent-flag",
            "true",
            "--recurrent-max-steps",
            "5",
            "--recurrent-initial-iterations",
            "5",
            "--recurrent-no-gradient-transition-count",
            "0",
            "--recurrent-supervision-configs",
            json.dumps(group),
        ],
    )
    wire = package.runtime_defaults_spec.parse_overrides(
        {"recurrent_supervision_configs": group}
    )
    assert (
        wire["recurrent_supervision_configs"] == parsed["recurrent_supervision_configs"]
    )
    config = package.build_configuration(
        experiment_task=TASK,
        config_overrides=parsed
        | dict(
            batch_size=2,
            hidden_dim=8,
            stack_num_layers=1,
            attn_num_heads=2,
            image_patch_stride=6,
            image_patch_size=8,
        ),
    )
    first, second = supervision_settings(config)[SupervisionSite.RECURRENT]
    assert isinstance(first, FuturePredictionSupervisionConfig)
    assert isinstance(first.loss, LossConfig)
    assert first.prediction_horizons == (1, 4) and first.steps == (1,)
    assert first.loss.options == (
        SupervisionLossOptions.COSINE,
        SupervisionLossOptions.SMOOTH_L1,
    )
    assert first.weight == 0.05 and second.weight == 0.02
    assert group == before
    with _cpu_seed(314):
        network = package.build_model(config).network.train()
        _, _, auxiliary = network(torch.randn(2, 3, 32, 32))
        auxiliary.backward()
        head = network.supervision.objectives[0].predictor
        assert head.weight.grad.isfinite().all() and head.weight.grad.abs().sum() > 0


def test_unrelated_task_and_causal_packages_do_not_offer_silent_supervision():
    for name in ("gpt/linear", "mlp_mixer/linear", "transformer/linear"):
        package = model_package(name)
        assert package is not None
        spec = package.runtime_defaults_spec
        assert not any("_SUPERVISION_" in key for key in spec.supported_keys)
    vision = model_package("vit/linear")
    language = model_package("bert/linear")
    assert vision is not None and language is not None
    with pytest.raises(ValueError, match="supervision"):
        vision.build_configuration(
            config_overrides={
                "output_supervision_option": SupervisionOptions.EMBEDDING_RECONSTRUCTION
            }
        )
    with pytest.raises(ValueError, match="CLASSIFICATION_CONSISTENCY"):
        language.build_configuration(
            config_overrides={
                "output_supervision_option": SupervisionOptions.CLASSIFICATION_CONSISTENCY
            }
        )


def test_typed_cli_option_changes_network_auxiliary_and_encoder_gradient():
    package = model_package("vit/linear")
    assert package is not None
    overrides = cli_values(
        package,
        [
            "--experiment-task",
            TASK.command_name,
            "--output-supervision-option",
            "EMBEDDING_RECONSTRUCTION",
            "--output-supervision-loss",
            "MSE",
            "--output-supervision-weight",
            "0.25",
        ],
    )
    values = dict(
        batch_size=2,
        hidden_dim=8,
        stack_num_layers=1,
        attn_num_heads=2,
        image_patch_stride=6,
        image_patch_size=8,
        cluster_flag=False,
    )
    with _cpu_seed(945):
        config = package.build_configuration(
            experiment_task=TASK, config_overrides=values | overrides
        )
        network = package.build_model(config).network.train()
        (binding,) = network.supervision.bindings
        assert binding.site is SupervisionSite.OUTPUT
        assert binding.cfg.loss.options == (SupervisionLossOptions.MSE,)
        images = torch.randn(2, 3, 32, 32)
        mask = torch.zeros_like(images[:, :1], dtype=torch.bool)
        mask[:, :, :10, 4:18] = True
        _, _, auxiliary = network(images, mask=mask)
        assert auxiliary.isfinite() and auxiliary.item() > 0
        auxiliary.backward()
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in network.encoder.parameters()
        )


@pytest.mark.parametrize("name", ["vit/linear", "bert/linear"])
@pytest.mark.parametrize(
    ("site", "term", "message"),
    [
        (
            "output",
            {"frequency": "FrequencyOptions.SELECTED", "steps": [2]},
            "only one update",
        ),
        (
            "output",
            {
                "mask_config": {
                    "type": "MaskingConfig",
                    "scope": "MaskingScopeOptions.LOCAL",
                }
            },
            "internal site",
        ),
        ("output", {"input_dim": 137}, "needs input_dim=32"),
        ("layer", {"type": "FuturePredictionSupervisionConfig"}, "only one update"),
    ],
)
def test_configuration_checks_single_pass_settings_before_allocation(
    name, site, term, message
):
    package = model_package(name)
    request = InspectionRequest(
        "baseline",
        {
            "HIDDEN_DIM": 32,
            "RECURRENT_FLAG": False,
            f"{site.upper()}_SUPERVISION_CONFIGS": {
                "type": "SupervisionGroupConfig",
                "configs": [
                    {"type": "EmbeddingReconstructionSupervisionConfig", **term}
                ],
            },
        },
        experiment_task=TASK.command_name if name.startswith("vit") else None,
    )
    before = torch.random.get_rng_state()
    with pytest.raises(InspectionError, match=message):
        validate_configuration(package, request)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", ["vit/linear", "bert/linear"])
@pytest.mark.parametrize("site", ["LAYER", "RECURRENT"])
def test_configuration_uses_the_same_trm_gradient_window_as_execution(name, site):
    package = model_package(name)
    options = {
        "RECURRENT_FLAG": True,
        "RECURRENT_COMPOSITION_OPTION": "TinyRecursiveModelRecurrentConfig",
        "RECURRENT_ANSWER_UPDATE_COUNT": 5,
        "RECURRENT_LATENT_UPDATES_PER_ANSWER_UPDATE": 2,
        "RECURRENT_INITIAL_ITERATIONS": 2,
        f"{site}_SUPERVISION_CONFIGS": {
            "type": "SupervisionGroupConfig",
            "configs": [
                {
                    "type": "FuturePredictionSupervisionConfig",
                    "prediction_horizons": [4],
                }
            ],
        },
    }
    task = TASK.command_name if name.startswith("vit") else None
    before = torch.random.get_rng_state()
    with pytest.raises(
        InspectionError, match="5 answer updates in the gradient window, got 1"
    ):
        validate_configuration(
            package, InspectionRequest("baseline", options, experiment_task=task)
        )
    # An explicit zero prefix allows the future pair once warmup reaches five.
    validate_configuration(
        package,
        InspectionRequest(
            "baseline",
            options | {"RECURRENT_NO_GRADIENT_TRANSITION_COUNT": 0},
            experiment_task=task,
        ),
    )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", ["vit/linear", "bert/linear"])
def test_programmatic_recurrence_only_is_checked_before_parameters(name):
    from dataclasses import replace

    from emperor.layers import TinyRecursiveModelRecurrentConfig

    package = model_package(name)
    config = package.build_configuration(
        experiment_task=TASK if name.startswith("vit") else None,
        config_overrides=dict(
            recurrent_flag=True,
            recurrent_composition_option=TinyRecursiveModelRecurrentConfig,
            recurrent_answer_update_count=5,
            recurrent_latent_updates_per_answer_update=2,
        ),
    )
    experiment = config.experiment_config
    assert experiment.supervision is None
    local = replace(
        experiment.encoder_config,
        supervision_configs=[
            FuturePredictionSupervisionConfig(prediction_horizons=(4,))
        ],
    )
    replaced = replace(
        config, experiment_config=replace(experiment, encoder_config=local)
    )
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError, match="5 answer updates in the gradient window, got 1"
    ):
        package.build_model(replaced)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("kind", ["single", "trm"])
@pytest.mark.parametrize("owner", ["layer", "stack"])
def test_validate_owner_temporal_targets_before_allocating_outer_blocks(kind, owner):
    from dataclasses import replace

    from emperor.layers import TinyRecursiveModelRecurrentConfig

    package = model_package("vit/linear")
    trm = dict(
        recurrent_flag=True,
        recurrent_composition_option=TinyRecursiveModelRecurrentConfig,
        recurrent_answer_update_count=5,
        recurrent_latent_updates_per_answer_update=2,
    )
    config = package.build_configuration(
        experiment_task=TASK,
        config_overrides=trm if kind == "trm" else {"recurrent_flag": False},
    )
    experiment = config.experiment_config
    encoder = experiment.encoder_config
    stack = encoder.block_config if kind == "trm" else encoder
    settings = [FuturePredictionSupervisionConfig(prediction_horizons=(4,))]
    if owner == "layer":
        stack = replace(
            stack,
            layer_config=replace(stack.layer_config, supervision_configs=settings),
        )
    else:
        stack = replace(stack, supervision_configs=settings)
    outer = replace(encoder, block_config=stack) if kind == "trm" else stack
    updated = replace(
        config, experiment_config=replace(experiment, encoder_config=outer)
    )
    before = torch.random.get_rng_state()
    with pytest.raises(
        ValueError, match="one update" if kind == "single" else "gradient window, got 1"
    ):
        package.build_model(updated)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", ["vit/linear", "bert/linear"])
def test_recurrent_layout_requirements_only_apply_inside_the_recurrence(name):
    from emperor.layers import FixedPointRecurrentConfig

    package = model_package(name)
    task = TASK if name.startswith("vit") else None
    options = dict(
        recurrent_flag=True, recurrent_composition_option=FixedPointRecurrentConfig
    )
    term = EmbeddingReconstructionSupervisionConfig()
    before = torch.random.get_rng_state()
    with pytest.raises(ValueError, match="standard, TRM or HRM"):
        package.build_configuration(
            experiment_task=task,
            config_overrides=options | {"recurrent_supervision_configs": [term]},
        )
    package.build_configuration(
        experiment_task=task,
        config_overrides=options | {"output_supervision_configs": [term]},
    )
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("name", ["vit/linear", "bert/linear"])
def test_single_output_and_window_settings_are_known_before_build(name):
    from emperor.layers import TinyRecursiveModelRecurrentConfig

    package = model_package(name)
    task = TASK if name.startswith("vit") else None
    with pytest.raises(
        ValueError, match=r"output\.embedding_reconstruction.*transformer.step"
    ):
        package.build_configuration(
            experiment_task=task,
            config_overrides=dict(
                output_supervision_configs=[
                    EmbeddingReconstructionSupervisionConfig(path="transformer.step")
                ],
            ),
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        package.build_configuration(
            experiment_task=task,
            config_overrides=dict(
                recurrent_flag=True,
                recurrent_composition_option=TinyRecursiveModelRecurrentConfig,
                recurrent_answer_update_count=5,
                recurrent_latent_updates_per_answer_update=2,
                recurrent_gradient_transition_count=2,
                recurrent_no_gradient_transition_count=0,
                recurrent_supervision_configs=[
                    EmbeddingReconstructionSupervisionConfig()
                ],
            ),
        )


def test_invalid_layer_template_is_reported_at_the_owner_before_allocation():
    from dataclasses import replace

    package = model_package("vit/linear")
    config = package.build_configuration(
        experiment_task=TASK, config_overrides={"recurrent_flag": False}
    )
    stack = config.experiment_config.encoder_config
    invalid = replace(stack.layer_config, supervision_configs=[17])
    experiment = replace(
        config.experiment_config, encoder_config=replace(stack, layer_config=invalid)
    )
    before = torch.random.get_rng_state()
    with pytest.raises(TypeError, match=r"LayerConfig\.supervision_configs\[0\]"):
        package.build_model(replace(config, experiment_config=experiment))
    assert torch.equal(before, torch.random.get_rng_state())


def test_named_template_shared_with_inner_ff_keeps_outer_step_window():
    from emperor.layers import TinyRecursiveModelRecurrentConfig

    package = model_package("vit/linear")
    config = package.build_configuration(
        experiment_task=TASK,
        config_overrides=dict(
            hidden_dim=8,
            attn_num_heads=2,
            stack_num_layers=1,
            recurrent_flag=True,
            recurrent_initial_iterations=5,
            recurrent_no_gradient_transition_count=0,
            recurrent_composition_option=TinyRecursiveModelRecurrentConfig,
            recurrent_answer_update_count=5,
            recurrent_latent_updates_per_answer_update=2,
            ff_recurrent_flag=True,
            ff_recurrent_max_steps=2,
        ),
    )
    outer = config.experiment_config.encoder_config
    inner = outer.block_config.layer_config.layer_model_config.feed_forward_config.stack_config
    term = FuturePredictionSupervisionConfig(
        path="transformer.step", prediction_horizons=(4,)
    )
    outer.supervision_configs = inner.supervision_configs = [term]
    model = package.build_model(config)
    (binding,) = model.network.supervision.bindings
    assert binding.paths == ("transformer.step",)
    assert term.input_dim is None
