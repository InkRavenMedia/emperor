import argparse

import pytest

from emperor.augmentations.adaptive_parameters import (
    MatrixBiasMixture,
    MatrixBiasMixtureConfig,
    MultiplicativeDecayConfig,
    OuterProductDynamicWeightConfig,
)
from model_runtime.inspection import configuration_schema
from model_runtime.packages import RuntimeDefaultsError
from models.catalog import model_package
from models.config_overrides import (
    add_config_override_arguments,
    extract_config_overrides,
)


def test_dense_bias_configuration_reaches_the_cli_and_configuration_schema():
    package = model_package("linears/linear_adaptive")
    fields = {field.key: field for field in configuration_schema(package).fields}
    choice = fields["INPUT_LAYER_BIAS_OPTION"]
    assert MatrixBiasMixtureConfig.__name__ in choice.choices
    assert "INPUT_LAYER_BIAS_MIXTURE_NUM_EXPERTS" in fields
    assert "INPUT_LAYER_BIAS_MIXTURE_ROUTER_GENERATOR_STACK_HIDDEN_DIM" in fields
    decay_field = fields["INPUT_LAYER_BIAS_DECAY_OPTION"]
    assert decay_field.flag == "--input-layer-bias-decay-option"
    assert set(decay_field.choices) == {
        "ExponentialDecayConfig",
        "LinearDecayConfig",
        "MultiplicativeDecayConfig",
    }
    assert "base adaptive parameter" in decay_field.description
    removed = ("BIAS_MIXTURE_TOP_K", "BIAS_MIXTURE_NORMALIZE_PROBABILITIES_FLAG")
    assert not any(key.endswith(removed) for key in fields)

    parser = argparse.ArgumentParser()
    arguments = add_config_override_arguments(parser, package)
    assert decay_field.flag in parser.format_help()
    args = parser.parse_args(
        [
            "--input-layer-bias-option",
            MatrixBiasMixtureConfig.__name__,
            "--input-layer-bias-mixture-num-experts",
            "5",
            "--input-layer-bias-mixture-router-generator-stack-independent-flag",
            "true",
            "--input-layer-bias-mixture-router-generator-stack-hidden-dim",
            "7",
            decay_field.flag,
            "MultiplicativeDecayConfig",
            "--input-layer-bias-decay-rate",
            "0.25",
            "--input-layer-bias-decay-warmup-batches",
            "2",
        ]
    )
    values, _ = extract_config_overrides(args, package, arguments)
    decay_values = {
        key: value
        for key, value in values.items()
        if key.startswith("input_layer_bias_decay_")
    }
    stored = package.runtime_defaults_spec.serialize_overrides(decay_values)
    assert package.runtime_defaults_spec.parse_overrides(stored) == decay_values
    configuration = package.build_configuration(config_overrides=values)
    model = package.build_model(configuration)
    (mixer,) = (
        module for module in model.modules() if isinstance(module, MatrixBiasMixture)
    )
    assert mixer.num_experts == mixer.model.output_dim == 5
    assert mixer.model.hidden_dim == 7
    assert mixer.cfg.decay_config == MultiplicativeDecayConfig(
        decay_rate=0.25, decay_warmup_batches=2
    )
    assert type(mixer._decay_policy) is MultiplicativeDecayConfig().registry_owner()


def test_package_default_decay_leaves_adaptive_owners_without_modules_or_buffers():
    package = model_package("linears/linear_adaptive")
    configuration = package.build_configuration(
        config_overrides={
            "input_layer_weight_option": OuterProductDynamicWeightConfig,
            "input_layer_bias_option": MatrixBiasMixtureConfig,
            "input_layer_bias_mixture_num_experts": 3,
        }
    )
    model = package.build_model(configuration)
    for config_type in (OuterProductDynamicWeightConfig, MatrixBiasMixtureConfig):
        owner_type = config_type().registry_owner()
        (owner,) = (
            module for module in model.modules() if isinstance(module, owner_type)
        )
        assert owner.cfg.decay_config is None
        assert owner._decay_policy is None
    assert not any("_decay_policy" in key for key in model.state_dict())


def test_old_decay_flags_and_disabled_choice_are_rejected():
    package = model_package("linears/linear_adaptive")
    spec = package.runtime_defaults_spec
    parser = argparse.ArgumentParser()
    add_config_override_arguments(parser, package)
    with pytest.raises(SystemExit):
        parser.parse_args(["--weight-decay-schedule", "LINEAR"])
    with pytest.raises(RuntimeDefaultsError, match="WEIGHT_DECAY_SCHEDULE"):
        spec.parse_overrides({"WEIGHT_DECAY_SCHEDULE": "LINEAR"})
    with pytest.raises(RuntimeDefaultsError, match="DISABLED"):
        spec.parse_overrides({"WEIGHT_DECAY_OPTION": "DISABLED"})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("INPUT_LAYER_BIAS_MIXTURE_TOP_K", "1"),
        ("INPUT_LAYER_BIAS_MIXTURE_NORMALIZE_PROBABILITIES_FLAG", "false"),
    ],
)
def test_runtime_override_parser_rejects_legacy_bias_controls(key, value):
    package = model_package("linears/linear_adaptive")
    for ignore_unknown in (False, True):
        with pytest.raises(
            RuntimeDefaultsError, match="incompatible with dense routing"
        ):
            package.runtime_defaults_spec.parse_overrides(
                {key: value}, ignore_unknown=ignore_unknown
            )
    assert (
        package.runtime_defaults_spec.parse_overrides(
            {key: "None", "unrelated_historical_field": "value"}, ignore_unknown=True
        )
        == {}
    )
