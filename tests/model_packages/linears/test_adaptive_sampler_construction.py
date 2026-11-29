import argparse

import pytest

from emperor.augmentations.adaptive_parameters import (
    MatrixBiasMixture,
    MatrixBiasMixtureConfig,
)
from model_runtime.inspection import configuration_schema
from model_runtime.packages import RuntimeDefaultsError
from models.catalog import model_package
from models.config_overrides import (
    add_config_override_arguments,
    extract_config_overrides,
)


def test_dense_bias_configuration_reaches_the_cli_and_workbench_schema():
    package = model_package("linears/linear_adaptive")
    fields = {field.key: field for field in configuration_schema(package).fields}
    choice = fields["INPUT_LAYER_BIAS_OPTION"]
    assert MatrixBiasMixtureConfig.__name__ in choice.choices
    assert "INPUT_LAYER_BIAS_MIXTURE_NUM_EXPERTS" in fields
    assert "INPUT_LAYER_BIAS_MIXTURE_ROUTER_GENERATOR_STACK_HIDDEN_DIM" in fields
    removed = ("BIAS_MIXTURE_TOP_K", "BIAS_MIXTURE_NORMALIZE_PROBABILITIES_FLAG")
    assert not any(key.endswith(removed) for key in fields)

    parser = argparse.ArgumentParser()
    arguments = add_config_override_arguments(parser, package)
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
        ]
    )
    values, _ = extract_config_overrides(args, package, arguments)
    configuration = package.build_configuration(config_overrides=values)
    model = package.build_model(configuration)
    (mixer,) = (
        module for module in model.modules() if isinstance(module, MatrixBiasMixture)
    )
    assert mixer.num_experts == mixer.model.output_dim == 5
    assert mixer.model.hidden_dim == 7


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("INPUT_LAYER_BIAS_MIXTURE_TOP_K", "1"),
        ("INPUT_LAYER_BIAS_MIXTURE_NORMALIZE_PROBABILITIES_FLAG", "false"),
    ],
)
def test_workbench_override_parser_rejects_legacy_bias_controls(key, value):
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
