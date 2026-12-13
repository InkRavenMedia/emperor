"""Model package calls enforce the same Neuron options as parsed CLI values."""

from types import ModuleType

import pytest

from emperor.config import ConfigBase, ModelConfig
from emperor.neuron import NeuronSequenceRoutingOptions
from models._cluster_config import (
    declare_cluster_defaults,
    pop_optional_cluster_options,
)
from models._tensor_cluster_adapter import TensorClusterPackageAdapter
from models.catalog import model_package


@pytest.mark.parametrize(
    ("name", "key", "value"),
    [
        ("gpt/linear", "cluster_routing_mode", NeuronSequenceRoutingOptions.LEARNED),
        ("gpt/linear", "cluster_beam_width", 2),
        (
            "linears/linear",
            "cluster_routing_mode",
            NeuronSequenceRoutingOptions.LEARNED,
        ),
        ("transformer/linear", "cluster_adaptive_router_flag", True),
        ("linears/linear", "cluster_terminal_z_axis_offset", 1),
        ("transformer/linear", "cluster_terminal_z_axis_offset", 1),
    ],
)
def test_hidden_and_obsolete_cluster_keys_fail_before_dispatch(
    name: str, key: str, value: object
) -> None:
    package = model_package(name)
    assert package is not None
    overrides = {"cluster_flag": True, key: value}
    with pytest.raises(ValueError, match=key):
        package.build_configuration(config_overrides=overrides)
    with pytest.raises(ValueError, match=key):
        package.bind_runtime_defaults(overrides)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("cluster_beam_width", True),
        ("cluster_beam_width", 1.0),
        ("cluster_growth_local_maturity_flag", "False"),
        ("cluster_terminal_sampler_num_topk_samples", False),
        ("cluster_mitosis_initialization_flag", 0),
    ],
)
def test_direct_cluster_overrides_are_checked_before_eliding_defaults(
    key: str, value: object
) -> None:
    package = model_package("transformer/linear")
    assert package is not None
    with pytest.raises(TypeError, match=key):
        package.build_configuration(config_overrides={"cluster_flag": True, key: value})


def test_advanced_cluster_defaults_honor_package_values_and_explicit_none() -> None:
    module = ModuleType("test_cluster_config")
    namespace = vars(module)
    namespace["__annotations__"] = {}
    declare_cluster_defaults(namespace)
    namespace.update(
        CLUSTER_FLAG=True,
        CLUSTER_BEAM_WIDTH=3,
        CLUSTER_ROUTING_MODE=NeuronSequenceRoutingOptions.LEARNED,
    )
    defaults = pop_optional_cluster_options({}, module)
    assert defaults is not None and defaults.advanced == {"CLUSTER_BEAM_WIDTH": 3}
    explicit = pop_optional_cluster_options({"cluster_beam_width": None}, module)
    assert explicit is not None and explicit.advanced == {}


def test_incomplete_package_cluster_defaults_are_rejected_before_consumption() -> None:
    module = ModuleType("test_cluster_config")
    overrides = {"cluster_flag": True}
    with pytest.raises(ValueError, match="CLUSTER_FLAG"):
        pop_optional_cluster_options(overrides, module)
    assert overrides == {"cluster_flag": True}


@pytest.mark.parametrize("name", ["linears/linear", "transformer/linear"])
def test_typed_cluster_overrides_are_not_consumed_on_the_callers_mapping(
    name: str,
) -> None:
    package = model_package(name)
    assert package is not None
    overrides = {
        "cluster_flag": True,
        "cluster_beam_width": 1,
        "cluster_initial_x_axis_total_neurons": None,
        "cluster_growth_threshold": None,
    }
    original = overrides.copy()
    package.bind_runtime_defaults(overrides)
    package.build_configuration(config_overrides=overrides)
    assert overrides == original


@pytest.mark.parametrize(
    "config", [ModelConfig(experiment_config=ConfigBase()), ModelConfig(hidden_dim=4)]
)
def test_missing_stage_configuration_fails_before_building_cluster(
    config: ModelConfig,
) -> None:
    module = ModuleType("test_cluster_config")
    namespace = vars(module)
    namespace["__annotations__"] = {}
    declare_cluster_defaults(namespace, tensor=True)
    options = pop_optional_cluster_options({"cluster_flag": True}, module)
    assert options is not None
    with pytest.raises(ValueError, match="experiment_config"):
        TensorClusterPackageAdapter().cluster_configuration(config, options)
