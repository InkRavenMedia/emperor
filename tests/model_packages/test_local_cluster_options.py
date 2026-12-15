from dataclasses import replace

import pytest

from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterGroupingScopeOptions as Scope,
)
from emperor.augmentations.adaptive_parameters import (
    AdaptiveParameterInputOrderOptions as Order,
)
from emperor.augmentations.adaptive_parameters import MeanGroupingConfig
from emperor.linears import LinearLayerConfig
from emperor.neuron import LocalSequenceLearningConfig, WeightedReadinessVoteConfig
from model_runtime.inspection import (
    InspectionRequest,
    configuration_schema,
    inspect_model,
)
from models.catalog import discover_model_packages, model_package


@pytest.mark.parametrize(
    "package", discover_model_packages(), ids=lambda package: package.catalog_key
)
def test_local_learning_follows_the_package_cluster_route(package):
    family = package.catalog_key.split("/")[0]
    fields = {field.key: field for field in configuration_schema(package).fields}
    spec = package.runtime_defaults_spec
    if family == "gpt":
        assert "LOCAL_LEARNING_FLAG" not in fields
        assert "LOCAL_LEARNING_FLAG" not in spec.supported_keys
        with pytest.raises(ValueError, match="local_learning_flag"):
            package.build_configuration(
                config_overrides={"cluster_flag": True, "local_learning_flag": True}
            )
        return
    controls = {key for key in spec.supported_keys if key.startswith("LOCAL_LEARNING_")}
    assert len(controls) == 19
    assert controls <= fields.keys()
    tensor = family in {"linears", "experts", "parametric"}
    dependencies = {rule.key for rule in fields["LOCAL_LEARNING_FLAG"].applicable_when}
    assert dependencies == (
        {"CLUSTER_FLAG"} if tensor else {"CLUSTER_FLAG", "CLUSTER_ROUTING_MODE"}
    )
    assert spec.current_value("LOCAL_LEARNING_FLAG") is False
    settings = {
        "cluster_flag": True,
        "cluster_x_axis_total_neurons": 2,
        "cluster_terminal_top_k": 2,
        "local_learning_flag": True,
        "local_learning_memory_flag": True,
        "local_learning_synthetic_flag": True,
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
        package.build_configuration(config_overrides={"local_learning_flag": True})
    with pytest.raises(ValueError, match="local_learning_flag"):
        package.build_configuration(
            config_overrides={"local_learning_memory_flag": False}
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
        "local_learning_flag": True,
        "local_learning_synthetic_flag": True,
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
