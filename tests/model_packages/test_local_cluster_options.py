from argparse import ArgumentParser
from dataclasses import replace
from random import Random

import pytest

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions as Scope,
)
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterInputOrderOptions as Order,
)
from emperor.augmentations.adaptive_parameters import MeanGroupingConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import (
    LocalSequenceLearningConfig,
    NeuronFeedbackOptions,
    NeuronSequenceRoutingOptions,
    WeightedReadinessVoteConfig,
)
from model_runtime.inspection import (
    InspectionRequest,
    configuration_schema,
    inspect_model,
    search_space_schema,
)
from model_runtime.packages import RuntimeDefaultsError
from model_runtime.runs import (
    PlanningBudget,
    RunRequest,
    SearchAxisSelection,
    SearchSpec,
    plan_runs,
)
from models.catalog import discover_model_packages, model_package
from models.config_overrides import (
    add_config_override_arguments,
    extract_config_overrides,
)


def test_feedback_cli_selector_and_search_use_enum_names():
    package = model_package("vit/linear")
    parser = ArgumentParser()
    keys = add_config_override_arguments(parser, package)
    args = parser.parse_args(
        [
            "--cluster-flag",
            "true",
            "--cluster-routing-mode",
            "LEARNED",
            "--feedback-option",
            "ALL",
        ]
    )
    settings, search = extract_config_overrides(args, package, keys)
    assert settings["feedback_option"] is NeuronFeedbackOptions.ALL
    assert not search
    config = package.build_configuration(config_overrides=settings)
    assert (
        config.experiment_config.encoder_config.learning_config.feedback.feedback_option
        is NeuronFeedbackOptions.ALL
    )
    args = parser.parse_args(["--search-set", "FEEDBACK_OPTION=DISABLED,MEMORY"])
    settings, search = extract_config_overrides(args, package, keys)
    assert not settings
    assert search == {
        "feedback_option": [
            NeuronFeedbackOptions.DISABLED,
            NeuronFeedbackOptions.MEMORY,
        ]
    }


@pytest.mark.parametrize("cluster_flag", [False, True])
def test_explicit_disabled_keeps_ordinary_configuration(cluster_flag):
    package = model_package("vit/linear")
    settings = {"cluster_flag": cluster_flag}
    if cluster_flag:
        settings.update(
            cluster_routing_mode=NeuronSequenceRoutingOptions.LEARNED,
            cluster_halting_flag=True,
            cluster_routing_balance_loss_weight=0.01,
        )
    ordinary = package.build_configuration(config_overrides=settings)
    disabled = package.build_configuration(
        config_overrides={**settings, "feedback_option": NeuronFeedbackOptions.DISABLED}
    )
    assert (
        disabled.experiment_config.encoder_config
        == ordinary.experiment_config.encoder_config
    )


@pytest.mark.parametrize(
    ("option", "control", "value"),
    [
        ("DISABLED", "shared_flag", False),
        ("RECONSTRUCTION", "memory_weight", 0.0),
        ("MEMORY", "readiness_flag", True),
        ("MEMORY", "synthetic_return_weight", 0.0),
        ("SYNTHETIC", "reconstruction_weight", 0.0),
        ("SYNTHETIC", "readiness_flag", False),
    ],
)
def test_feedback_rejects_settings_for_inactive_roles(option, control, value):
    package = model_package("linears/linear")
    key = f"local_learning_{control}"
    settings = {"cluster_flag": True, "feedback_option": option, key: value}
    parsed = package.runtime_defaults_spec.parse_overrides(settings)
    with pytest.raises(ValueError, match=key):
        package.build_configuration(config_overrides=parsed)


def test_feedback_selector_does_not_accept_boolean_overrides():
    package = model_package("linears/linear")
    with pytest.raises(RuntimeDefaultsError, match="feedback_option"):
        package.runtime_defaults_spec.parse_overrides({"feedback_option": False})
    with pytest.raises(TypeError, match="feedback_option"):
        package.build_configuration(config_overrides={"feedback_option": False})


def test_feedback_selector_cannot_be_supplied_twice():
    spec = model_package("vit/linear").runtime_defaults_spec
    settings = {
        "FEEDBACK_OPTION": NeuronFeedbackOptions.ALL,
        "feedback_option": NeuronFeedbackOptions.DISABLED,
    }
    for load in (
        spec.parse_overrides,
        spec.serialize_overrides,
        spec.validate_typed_overrides,
    ):
        with pytest.raises(RuntimeDefaultsError, match="FEEDBACK_OPTION"):
            load(settings)


def test_cli_rejects_repeated_feedback_choices_and_search_axes():
    package = model_package("vit/linear")
    parser = ArgumentParser()
    keys = add_config_override_arguments(parser, package)
    with pytest.raises(SystemExit):
        parser.parse_args(["--feedback-option", "ALL", "--feedback-option", "MEMORY"])
    args = parser.parse_args(
        [
            "--search-set",
            "FEEDBACK_OPTION=ALL",
            "--search-set",
            "feedback_option=MEMORY",
        ]
    )
    with pytest.raises(ValueError, match="feedback_option"):
        extract_config_overrides(args, package, keys)


@pytest.mark.parametrize("key", ["linears/linear", "gpt/linear"])
def test_unknown_feedback_controls_are_rejected_even_for_historical_settings(key):
    spec = model_package(key).runtime_defaults_spec
    for load in (spec.parse_overrides, spec.serialize_overrides):
        assert load({"unrelated_control": False}, ignore_unknown=True) == {}
        with pytest.raises(RuntimeDefaultsError, match="local-learning"):
            load({"local-learning-unsupported-flag": False}, ignore_unknown=True)
        if key == "gpt/linear":
            with pytest.raises(RuntimeDefaultsError, match="feedback_option"):
                load({"feedback_option": "ALL"}, ignore_unknown=True)


@pytest.mark.parametrize("key", ["linears/linear", "vit/linear"])
def test_feedback_search_axis_is_available_only_when_explicitly_selected(key):
    package = model_package(key)
    choices = tuple(option.name for option in NeuronFeedbackOptions)
    axes = {axis.key: axis for axis in search_space_schema(package).axes}
    assert axes["FEEDBACK_OPTION"].values == choices
    settings = {"cluster_flag": True}
    if "CLUSTER_ROUTING_MODE" in package.runtime_defaults_spec.supported_keys:
        settings["cluster_routing_mode"] = "LEARNED"
    request = RunRequest(
        presets=("baseline",),
        datasets=(package.resolve_dataset(None).__name__,),
        overrides=settings,
        search=SearchSpec(
            mode="grid", axes=(SearchAxisSelection(key="FEEDBACK_OPTION"),)
        ),
    )
    plan = plan_runs(package, request)
    assert [run.overrides["FEEDBACK_OPTION"] for run in plan.runs] == list(choices)
    for run in plan.runs:
        parsed = package.runtime_defaults_spec.parse_overrides(run.overrides)
        package.build_configuration(config_overrides=parsed)

    implicit = plan_runs(
        package,
        replace(request, search=SearchSpec(mode="random", random_samples=1)),
        budget=PlanningBudget.unlimited(),
        random_source=Random(1),
    )
    assert "FEEDBACK_OPTION" not in {axis.key for axis in implicit.search.axes}


@pytest.mark.parametrize(
    "package", discover_model_packages(), ids=lambda package: package.catalog_key
)
def test_local_learning_follows_the_package_cluster_route(package):
    family = package.catalog_key.split("/")[0]
    fields = {field.key: field for field in configuration_schema(package).fields}
    axes = {axis.key: axis for axis in search_space_schema(package).axes}
    spec = package.runtime_defaults_spec
    if family == "gpt":
        assert "FEEDBACK_OPTION" not in fields
        assert "FEEDBACK_OPTION" not in axes
        assert "FEEDBACK_OPTION" not in spec.supported_keys
        with pytest.raises(ValueError, match="feedback_option"):
            package.build_configuration(
                config_overrides={"cluster_flag": True, "feedback_option": "ALL"}
            )
        return
    controls = {key for key in spec.supported_keys if key.startswith("LOCAL_LEARNING_")}
    assert len(controls) == 16
    assert controls <= fields.keys()
    selector = fields["FEEDBACK_OPTION"]
    assert selector.default == "DISABLED"
    assert selector.choices == (
        "DISABLED",
        "RECONSTRUCTION",
        "MEMORY",
        "SYNTHETIC",
        "ALL",
    )
    assert selector.flag == "--feedback-option"
    assert axes["FEEDBACK_OPTION"].values == selector.choices
    tensor = family in {"linears", "experts", "parametric"}
    dependencies = {rule.key for rule in selector.applicable_when}
    assert dependencies == (
        {"CLUSTER_FLAG"} if tensor else {"CLUSTER_FLAG", "CLUSTER_ROUTING_MODE"}
    )
    settings = {
        "cluster_flag": True,
        "cluster_x_axis_total_neurons": 2,
        "cluster_terminal_top_k": 2,
        "feedback_option": "ALL",
        "local_learning_readiness_flag": True,
        "local_learning_memory_config": LinearLayerConfig(bias_flag=False),
    }
    if not tensor:
        settings["cluster_routing_mode"] = "LEARNED"
    restored = spec.parse_overrides(spec.serialize_overrides(settings))
    config = package.build_configuration(config_overrides=restored)
    stages = config.experiment_config
    cluster = stages.model_config.cluster_config if tensor else stages.encoder_config
    assert cluster.sequence_preserve_positions is (None if tensor else True)
    assert cluster.neuron_config.terminal_config.sampler_config.top_k == 2
    learning = cluster.learning_config
    assert isinstance(learning, LocalSequenceLearningConfig)
    assert isinstance(learning.exit, WeightedReadinessVoteConfig)
    assert learning.feedback.feedback_option.name == "ALL"
    assert learning.feedback.memory is not None
    assert learning.feedback.synthetic is not None
    assert learning.feedback.projections.trunk.input_dim == config.hidden_dim
    assert learning.feedback.projections.memory_readout.bias_flag is False


@pytest.mark.parametrize(
    "key",
    [
        "linears/linear",
        "transformer/linear",
        "bert/linear",
        "mlp_mixer/linear",
        "vit/linear",
    ],
)
def test_local_options_require_active_cluster_and_role(key):
    package = model_package(key)
    with pytest.raises(ValueError, match="cluster_flag"):
        package.build_configuration(
            config_overrides={"feedback_option": NeuronFeedbackOptions.RECONSTRUCTION}
        )
    with pytest.raises(ValueError, match="feedback_option"):
        package.build_configuration(
            config_overrides={"local_learning_memory_weight": 0.0}
        )


@pytest.mark.parametrize(
    "key",
    [
        "vit/linear",
        "mlp_mixer/linear",
        "transformer/linear",
        "bert/linear",
        "linears/linear",
        "experts/linear",
        "parametric/parametric_matrix",
    ],
)
def test_inspection_uses_routed_length_for_adaptive_feedback(key):
    package = model_package(key)
    spec = package.runtime_defaults_spec
    settings = {
        "cluster_flag": True,
        "feedback_option": "SYNTHETIC",
    }
    if "MODEL_DIM" in spec.supported_keys:
        settings.update(model_dim=8, source_sequence_length=6, target_sequence_length=8)
    else:
        settings["hidden_dim"] = 8
    if "CLUSTER_ROUTING_MODE" in spec.supported_keys:
        settings["cluster_routing_mode"] = "LEARNED"
    config = package.build_configuration(
        config_overrides=spec.parse_overrides(settings)
    )
    stages = config.experiment_config
    if hasattr(stages, "encoder_config"):
        cluster = stages.encoder_config
        length = getattr(stages, "source_sequence_length", config.sequence_length)
    else:
        cluster = stages.model_config.cluster_config
        length = 1
    template = cluster.learning_config.feedback.projections.trunk
    for given in (length + 1, length):
        grouping = MeanGroupingConfig(
            scope=Scope.SEQUENCE,
            sequence_length=given,
            input_order=Order.BATCH_FIRST,
            chunk_size=1,
        )
        augmentation = replace(
            template.adaptive_augmentation_config, grouping_config=grouping
        )
        settings["local_learning_synthetic_config"] = replace(
            template, adaptive_augmentation_config=augmentation
        )
        overrides = spec.serialize_overrides(settings)
        if given != length:
            with pytest.raises(
                ValueError, match=rf"synthetic.*sequence_length.*{length}"
            ):
                package.build_configuration(
                    config_overrides=spec.parse_overrides(overrides)
                )
        else:
            result = inspect_model(
                package,
                InspectionRequest(
                    preset=package.preset_name(package.default_preset),
                    overrides=overrides,
                ),
            )
            assert result.parameter_count > 0
