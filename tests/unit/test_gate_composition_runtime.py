import argparse
import json
from dataclasses import dataclass
from types import ModuleType

import pytest

from emperor.config import ConfigBase
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerConfig,
    LayerGateOptions,
    LayerNormPositionOptions,
    LayerStackConfig,
    SwiGLUGateConfig,
)
from emperor.linears import LinearLayerConfig
from model_runtime.cli._wire_inspection import (
    configuration_schema_from_wire,
    configuration_schema_to_wire,
)
from model_runtime.inspection import configuration_schema
from model_runtime.packages import (
    ConfigValueError,
    RuntimeDefaultsError,
    parse_config_value,
    register_config_object_type,
    serialize_config_value,
)
from model_runtime.runs import (
    InvalidRunRequest,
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


def _package(name="linears/linear"):
    selected = model_package(name)
    assert selected is not None
    return selected


def test_selectors_cover_real_switches_and_do_not_expand_implicit_search():
    count = 0
    for package in discover_model_packages():
        defaults = package.runtime_defaults_spec
        keys = set(defaults.supported_keys)
        selectors = {key for key in keys if key.endswith("GATE_COMPOSITION_OPTION")}
        assert selectors == {
            key.removesuffix("STACK_GATE_FLAG") + "GATE_COMPOSITION_OPTION"
            for key in keys
            if key.endswith("STACK_GATE_FLAG")
        }
        assert not any(
            key.endswith("GATE_COMPOSITION_OPTION")
            for key, _ in defaults.ordered_search_items()
        )
        fields = {field.key: field for field in configuration_schema(package).fields}
        for key in selectors:
            field = fields[key]
            assert field.default is None and field.nullable and field.preserve_explicit
            assert (
                tuple(choice.name for choice in field.gate_compositions)
                == field.choices
            )
            assert "SwiGLUGateConfig" in field.choices
            assert "GateCompositionConfig" not in field.choices
            assert key.replace("GATE_COMPOSITION_OPTION", "STACK_GATE_FLAG") in fields
        count += len(selectors)
    assert count == 204


def test_choice_metadata_and_wire_round_trip():
    schema = configuration_schema(_package("transformer/linear"))
    assert (
        configuration_schema_from_wire(configuration_schema_to_wire(schema)) == schema
    )
    fields = {field.key: field for field in schema.fields}
    field = fields["ENCODER_FF_GATE_COMPOSITION_OPTION"]
    assert field.gate_parent == "FF_GATE_COMPOSITION_OPTION"
    choices = {choice.name: choice for choice in field.gate_compositions}
    swiglu = choices["SwiGLUGateConfig"]
    assert swiglu.parallel and swiglu.value_activation == "DISABLED"
    assert swiglu.gate_activation == "SILU" and swiglu.operation == "MULTIPLIER"
    assert choices["PartialGateConfig"].gate_activation is None
    assert choices["GateConfig"].operation is None
    assert fields["FF_GATE_ACTIVATION"].preserve_explicit


def test_cli_keeps_none_and_rejects_repeated_gate_edits():
    package = _package()
    parser = argparse.ArgumentParser()
    keys = add_config_override_arguments(parser, package)
    args = parser.parse_args(
        [
            "--gate-composition-option",
            "SwiGLUGateConfig",
            "--stack-gate-flag",
            "true",
            "--gate-activation",
            "None",
        ]
    )
    overrides, _ = extract_config_overrides(args, package, keys)
    assert overrides["gate_composition_option"] is SwiGLUGateConfig
    assert "gate_activation" in overrides and overrides["gate_activation"] is None
    with pytest.raises(ValueError, match="gate_activation"):
        package.bind_runtime_defaults(overrides)
    with pytest.raises(SystemExit):
        parser.parse_args(["--gate-activation", "None", "--gate-activation", "SILU"])


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("gate_activation", None),
        ("gate_activation", ActivationOptions.DISABLED),
        ("gate_activation", ActivationOptions.SILU),
        ("gate_activation", ActivationOptions.SIGMOID),
        ("stack_activation", ActivationOptions.DISABLED),
        ("stack_activation", ActivationOptions.GELU),
        ("gate_option", LayerGateOptions.MULTIPLIER),
        ("gate_option", None),
    ],
)
def test_direct_bind_rejects_supplied_owned_fields(key, value):
    with pytest.raises(ValueError, match=key):
        _package().bind_runtime_defaults(
            {
                "stack_gate_flag": True,
                "gate_composition_option": SwiGLUGateConfig,
                key: value,
            }
        )


@pytest.mark.parametrize(
    "value",
    [
        "GateCompositionConfig",
        "ActivationOptions",
        "Unknown",
        '{"type":"SwiGLUGateConfig"}',
    ],
)
def test_invalid_selector_rejected_on_parse(value):
    with pytest.raises(RuntimeDefaultsError, match="gate_composition_option"):
        _package().runtime_defaults_spec.parse_overrides(
            {"gate_composition_option": value}
        )


def test_projected_and_mixer_defaults_conflict_only_when_supplied():
    translation = _package("transformer/linear")
    with pytest.raises(ValueError, match="ff_gate_activation"):
        translation.bind_runtime_defaults(
            {
                "ff_stack_gate_flag": True,
                "encoder_ff_gate_composition_option": SwiGLUGateConfig,
                "ff_gate_activation": None,
            }
        )
    with pytest.raises(ValueError, match="decoder_ff_gate_option"):
        translation.bind_runtime_defaults(
            {
                "ff_stack_gate_flag": True,
                "ff_gate_composition_option": SwiGLUGateConfig,
                "decoder_ff_gate_option": LayerGateOptions.MULTIPLIER,
            }
        )
    with pytest.raises(ValueError, match="stack_activation"):
        _package("mlp_mixer/linear").bind_runtime_defaults(
            {
                "token_mixer_stack_gate_flag": True,
                "token_mixer_gate_composition_option": SwiGLUGateConfig,
                "stack_activation": ActivationOptions.GELU,
            }
        )


def test_search_validates_merged_rows_and_preserves_choice_and_source():
    package = _package()
    search = SearchSpec(
        mode="grid",
        axes=(
            SearchAxisSelection(
                key="gate_composition_option", values=("GateConfig", "SwiGLUGateConfig")
            ),
        ),
    )

    def plan(**edits):
        return plan_runs(
            package,
            RunRequest(
                presets=("baseline",),
                datasets=("Mnist",),
                search=search,
                overrides=edits,
            ),
        )

    rows = plan(stack_gate_flag=True).runs
    assert [row.overrides["GATE_COMPOSITION_OPTION"] for row in rows] == [
        "GateConfig",
        "SwiGLUGateConfig",
    ]
    assert all(row.parameters[-1].source == "search" for row in rows)
    with pytest.raises(InvalidRunRequest, match="gate_activation"):
        plan(stack_gate_flag=True, gate_activation="SIGMOID")
    with pytest.raises(InvalidRunRequest, match="stack_gate_flag"):
        plan(stack_gate_flag=False)


@pytest.mark.parametrize("shared", [False, True])
def test_config_json_preserves_inherited_activation_and_rejects_explicit_null(shared):
    gate = SwiGLUGateConfig()

    def make_layer(**assignments):
        if shared:
            return LayerStackConfig(
                shared_gate_config=gate, layer_config=LayerConfig(**assignments)
            )
        return LayerConfig(gate_config=gate, **assignments)

    payload = json.loads(serialize_config_value(make_layer()))
    assert "activation" not in (payload["layer_config"] if shared else payload)
    with pytest.raises(ValueError, match="activation"):
        serialize_config_value(make_layer(activation=None))


@pytest.mark.parametrize(
    "model, scope, field",
    [
        ("bert/linear", "ff_", "stack_activation"),
        ("gpt/linear", "attn_", "stack_activation"),
        ("vit/expert_linear_adaptive", "ff_", "stack_activation"),
        ("bert/expert_linear_adaptive", "", "ff_stack_activation"),
        ("gpt/expert_linear_adaptive", "", "ff_stack_activation"),
        ("vit/expert_linear_adaptive", "", "ff_stack_activation"),
    ],
)
def test_inherited_activation_provenance_matches_schema(model, scope, field):
    package = _package(model)
    key = scope + "gate_composition_option"
    fields = {field.key: field for field in configuration_schema(package).fields}
    assert fields[key.upper()].gate_activation_source == field.upper()
    with pytest.raises(ValueError, match=f"{field}=GELU"):
        package.bind_runtime_defaults(
            {
                scope + "stack_gate_flag": True,
                key: SwiGLUGateConfig,
                field: ActivationOptions.GELU,
            }
        )


def test_nested_json_cannot_silently_discard_ungated_default():
    layer = LayerConfig(
        activation=ActivationOptions.GELU, gate_config=SwiGLUGateConfig()
    ).use_gate_defaults()
    with pytest.raises(ValueError, match="ungated layers"):
        serialize_config_value(layer)


def test_preset_switch_enables_a_sparse_selector_without_inventing_overrides():
    package = _package()
    plan = plan_runs(
        package,
        RunRequest(
            presets=("gating",),
            datasets=("Mnist",),
            overrides={"gate_composition_option": "SwiGLUGateConfig"},
        ),
    )
    assert dict(plan.runs[0].overrides) == {
        "GATE_COMPOSITION_OPTION": "SwiGLUGateConfig"
    }


def test_explicit_none_cannot_replace_broadcast_gate_on_enabled_path():
    with pytest.raises(ValueError, match="encoder_ff_gate_composition_option=None"):
        _package("transformer/linear").bind_runtime_defaults(
            {
                "ff_stack_gate_flag": True,
                "ff_gate_composition_option": SwiGLUGateConfig,
                "encoder_ff_gate_composition_option": None,
            }
        )


@dataclass
class _RegisteredController(ConfigBase):
    scale: float = 1.0


def _read_gate(payload):
    module = ModuleType("test_gate_settings")
    module.__annotations__ = {"ROLE": ConfigBase | None}
    return parse_config_value(module, "ROLE", json.dumps(payload))


def test_json_gate_controller_round_trip_keeps_independent_activations():
    from models._projection_model import default_adaptive_projection

    register_config_object_type(_RegisteredController)
    linear = LinearLayerConfig(bias_flag=False)
    layer = LayerConfig(
        layer_model_config=linear,
        activation=ActivationOptions.TANH,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
    )
    stack = LayerStackConfig(
        hidden_dim=7,
        num_layers=2,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=True,
        layer_config=layer,
    )
    adaptive = default_adaptive_projection(hidden_dim=7, num_layers=1)
    for controller in (
        linear,
        layer,
        stack,
        adaptive,
        _RegisteredController(scale=0.5),
    ):
        gate = SwiGLUGateConfig(input_dim=5, output_dim=3, model_config=controller)
        encoded = serialize_config_value(gate)
        restored = _read_gate(json.loads(encoded))
        assert restored == gate
        assert type(restored.model_config) is type(controller)
        assert serialize_config_value(restored) == encoded
        assert restored.fixed_activation() is ActivationOptions.SILU
    assert stack.layer_config.activation is ActivationOptions.TANH


@pytest.mark.parametrize(
    "model",
    [
        {"type": "some_untrusted_module.NoSuchControllerConfig"},
        {"$class": "LinearLayerConfig"},
        "SILU",
        1,
    ],
)
def test_json_rejects_unknown_and_non_config_gate_controllers(model):
    with pytest.raises(ConfigValueError):
        _read_gate({"type": "SwiGLUGateConfig", "model_config": model})


@pytest.mark.parametrize("key", ["activation", "option"])
def test_json_controller_does_not_unlock_owned_gate_fields(key):
    with pytest.raises(ConfigValueError, match=key):
        _read_gate(
            {
                "type": "SwiGLUGateConfig",
                "model_config": {
                    "type": "LayerConfig",
                    "activation": "ActivationOptions.RELU",
                },
                key: None,
            }
        )


@pytest.mark.parametrize("postprocess", [None, False, True])
def test_cli_honors_controller_output_independently_of_gate_activation(postprocess):
    package = _package()
    parser = argparse.ArgumentParser()
    keys = add_config_override_arguments(parser, package)
    arguments = [
        "--stack-gate-flag",
        "true",
        "--gate-composition-option",
        "SwiGLUGateConfig",
        "--gate-stack-independent-flag",
        "true",
        "--gate-stack-activation",
        "TANH",
    ]
    if postprocess is not None:
        arguments += ["--gate-stack-apply-output-postprocessing-flag", str(postprocess)]
    edits, _ = extract_config_overrides(parser.parse_args(arguments), package, keys)
    config = package.build_configuration(config_overrides=edits)
    gate = config.experiment_config.model_config.layer_config.gate_config
    assert gate.fixed_activation() is ActivationOptions.SILU
    assert gate.model_config.layer_config.activation is ActivationOptions.TANH
    assert gate.model_config.apply_output_postprocessing_flag is bool(postprocess)
    assert ("gate_stack_apply_output_postprocessing_flag" in edits) == (
        postprocess is not None
    )


def test_controller_output_request_needs_an_independent_stack():
    with pytest.raises(ValueError, match="gate_stack_independent_flag=True"):
        _package().bind_runtime_defaults(
            {
                "stack_gate_flag": True,
                "gate_composition_option": SwiGLUGateConfig,
                "gate_stack_apply_output_postprocessing_flag": True,
            }
        )
