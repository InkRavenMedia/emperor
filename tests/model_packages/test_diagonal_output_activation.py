from collections.abc import Iterator, Mapping
from dataclasses import fields, is_dataclass

import pytest

from emperor.augmentations.adaptive_parameters import (
    AntiDynamicDiagonalConfig,
    DynamicDiagonalConfig,
)
from emperor.layers import ActivationOptions
from model_runtime.inspection import configuration_schema
from model_runtime.packages import ModelPackage
from models.catalog import discover_model_packages
from models.cli_selection import resolve_cli_selection
from models.experiment_cli_parser import get_experiment_parser


def _diagonal_configs(value: object, seen: set[int]) -> Iterator[DynamicDiagonalConfig]:
    if id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, DynamicDiagonalConfig):
        yield value
    elif is_dataclass(value) and not isinstance(value, type):
        for config_field in fields(value):
            yield from _diagonal_configs(getattr(value, config_field.name), seen)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _diagonal_configs(item, seen)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _diagonal_configs(item, seen)


@pytest.mark.parametrize(
    "package", discover_model_packages(), ids=lambda package: package.catalog_key
)
def test_every_adaptive_diagonal_group_exposes_and_applies_output_activation(
    package: ModelPackage, subtests
) -> None:
    supported = set(package.runtime_defaults_spec.supported_keys)
    diagonal_options = sorted(
        key
        for key in supported
        if key == "DIAGONAL_OPTION" or key.endswith("_DIAGONAL_OPTION")
    )
    schema = {field.key: field for field in configuration_schema(package).fields}
    parser = get_experiment_parser(package)
    for option in diagonal_options:
        activation = option.removesuffix("OPTION") + "OUTPUT_ACTIVATION"
        with subtests.test(group=option):
            assert activation in supported
            field = schema[activation]
            assert field.flag == "--" + activation.lower().replace("_", "-")
            assert field.default == "DISABLED" or (
                field.nullable and field.default is None
            )
            assert set(field.choices) == set(ActivationOptions.__members__)
            args = parser.parse_args(["--all-presets", field.flag, "TANH"])
            selection = resolve_cli_selection(
                args, package, package.preset_type, build_monitor_callbacks=False
            )
            assert selection.config_overrides == {
                activation.lower(): ActivationOptions.TANH
            }
            # Mark the selected group with a distinct implementation.
            overrides = {option.lower(): AntiDynamicDiagonalConfig}
            if option + "_FLAG" in supported:
                overrides[(option + "_FLAG").lower()] = True
            default_config = package.build_configuration(config_overrides=overrides)
            assert {
                diagonal.output_activation
                for diagonal in _diagonal_configs(default_config, set())
            } == {ActivationOptions.DISABLED}
            selected_config = package.build_configuration(
                config_overrides={**overrides, **selection.config_overrides}
            )
            diagonals = list(_diagonal_configs(selected_config, set()))
            assert any(
                isinstance(diagonal, AntiDynamicDiagonalConfig)
                for diagonal in diagonals
            )
            for diagonal in diagonals:
                expected_activation = (
                    ActivationOptions.TANH
                    if isinstance(diagonal, AntiDynamicDiagonalConfig)
                    else ActivationOptions.DISABLED
                )
                assert diagonal.output_activation is expected_activation
