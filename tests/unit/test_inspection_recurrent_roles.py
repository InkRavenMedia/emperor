from dataclasses import dataclass, replace
from types import ModuleType

import pytest
import torch

from emperor.config import ConfigBase
from emperor.layers import (
    ActivationOptions,
    HierarchicalReasoningModelRecurrentConfig,
    LayerConfig,
    LayerNormPositionOptions,
    LayerState,
    NormalizationOptions,
)
from emperor.linears import LinearLayerConfig
from model_runtime.inspection import InspectionError
from model_runtime.inspection.preflight import preflight_inspection_configuration
from model_runtime.packages import (
    ConfigValueError,
    parse_config_value,
    serialize_config_value,
)
from model_runtime.runs.checkpoints import (
    InvalidCheckpointContinuation,
    _strict_preload_model_state,
)
from models.catalog import model_package


@dataclass
class _Projection(ConfigBase):
    dtype: object = None
    structure: object = None
    optional: float | None = 1.0


def test_nested_role_json_is_lossless():
    from model_runtime.packages import register_config_object_type

    register_config_object_type(_Projection)
    register_config_object_type(_Projection)
    module = ModuleType("test_config")
    module.__annotations__ = {"ROLE": ConfigBase | None}
    module.ActivationOptions = ActivationOptions
    role = _Projection(
        dtype=torch.float32,
        structure={
            "layers": [(_Projection(dtype=torch.bfloat16), False, 0, None)],
            "activation": ActivationOptions.TANH,
            "literal": "ActivationOptions.TANH",
        },
        optional=None,
    )
    encoded = serialize_config_value(role)
    assert isinstance(encoded, str)
    assert parse_config_value(module, "ROLE", encoded) == role
    for raw in (
        '{"type":"os.system"}',
        '{"type":"_Projection","dtype":{"$dtype":"load"}}',
    ):
        with pytest.raises(ConfigValueError):
            parse_config_value(module, "ROLE", raw)
    with pytest.raises(TypeError):
        register_config_object_type(str)


def test_unsupported_object_does_not_degrade_to_repr():
    with pytest.raises(ConfigValueError, match="_Projection"):
        serialize_config_value(_Projection(dtype=object()))


def _config():
    low = LayerConfig(
        layer_model_config=LinearLayerConfig(bias_flag=True),
        activation=ActivationOptions.TANH,
        dropout_probability=0.0,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        normalization=NormalizationOptions.RMS_NORM,
    )
    return HierarchicalReasoningModelRecurrentConfig(
        input_dim=4,
        output_dim=4,
        low_block_config=low,
        high_block_config=replace(low, activation=ActivationOptions.RELU),
        low_cycles=2,
        high_cycles=3,
        initial_iterations=2,
        iteration_increment=1,
        forward_calls_before_iteration_increment=4,
        smooth_iteration_growth_flag=True,
        no_gradient_transition_count=0,
        initialization_standard_deviation=1.0,
        recurrent_layer_norm_position=LayerNormPositionOptions.DISABLED,
        recurrent_normalization=NormalizationOptions.RMS_NORM,
    )


def test_resume_checks_semantics_separately_from_weight_transfer(tmp_path):
    cfg = _config()
    source = cfg.build()
    source.recurrent_iteration_schedule.record_successful_forward(4)
    path = tmp_path / "weights.pt"
    torch.save(source.state_dict(), path)
    state = torch.load(path, weights_only=True)
    restored = cfg.build()
    _strict_preload_model_state(state, restored)
    inputs = torch.randn(1, 3, 4)

    def forward(module):
        x = inputs.clone().requires_grad_()
        y = module(LayerState(x)).hidden
        y.sum().backward()
        return [y, x.grad, *(p.grad for p in module.parameters())]

    for first, second in zip(forward(source), forward(restored), strict=True):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    for changed in (
        replace(cfg, high_cycles=4),
        replace(cfg, high_block_config=cfg.low_block_config),
        replace(cfg, low_cycles=3),
        replace(cfg, no_gradient_transition_count=None, gradient_transition_count=2),
    ):
        model = changed.build()
        with pytest.raises(InvalidCheckpointContinuation, match="recurrent"):
            _strict_preload_model_state(state, model)
        # Legacy weights without metadata remain transferable.
        _strict_preload_model_state(dict(state), model)


def test_preflight_budgets_two_independent_blocks_and_limits_cycles():
    from emperor.layers import TinyRecursiveModelRecurrentConfig

    package = model_package("vit/expert_linear_adaptive")

    def estimate(option, **kwargs):
        return preflight_inspection_configuration(
            package,
            dict(recurrent_flag=True, recurrent_composition_option=option, **kwargs),
            package.resolve_preset("BASELINE"),
        )

    hrm = HierarchicalReasoningModelRecurrentConfig
    assert estimate(hrm) > estimate(TinyRecursiveModelRecurrentConfig)
    with pytest.raises(InspectionError, match="(?i)transition"):
        estimate(hrm, recurrent_high_cycles=1024, recurrent_low_cycles=32)
    with pytest.raises(InspectionError, match="hidden_dim"):
        from emperor.layers import LayerStackConfig

        estimate(hrm, recurrent_low_block_config=LayerStackConfig(hidden_dim=10**9))


def test_nested_role_estimate_adds_siblings_instead_of_multiplying_them():
    from emperor.layers import LayerStackConfig

    package = model_package("vit/expert_linear_adaptive")
    layer = LayerStackConfig(
        num_layers=5, hidden_dim=32, layer_config=_config().low_block_config
    )
    overrides = dict(
        recurrent_flag=True,
        recurrent_composition_option=HierarchicalReasoningModelRecurrentConfig,
        recurrent_high_block_config=_Projection(structure=[layer] * 10),
    )
    preflight_inspection_configuration(
        package, overrides, package.resolve_preset("BASELINE")
    )


def test_run_plan_rejects_inactive_roles_and_respects_preset_defaults():
    from model_runtime.runs import InvalidRunRequest, RunRequest, plan_runs

    package = model_package("linears/linear")

    def plan(preset, **options):
        return plan_runs(
            package,
            RunRequest(presets=(preset,), datasets=("Mnist",), overrides=options),
        )

    role = _config().low_block_config
    option = HierarchicalReasoningModelRecurrentConfig.__name__
    for flags in (
        dict(recurrent_flag=True),
        dict(recurrent_flag=False, recurrent_composition_option=option),
        dict(
            recurrent_flag=True,
            recurrent_composition_option="TinyRecursiveModelRecurrentConfig",
        ),
    ):
        with pytest.raises(InvalidRunRequest, match="(?i)recurrent_low_block_config"):
            plan("baseline", recurrent_low_block_config=role, **flags)
    assert plan("baseline", recurrent_low_block_config=None).runs
    assert plan(
        "recurrent",
        recurrent_low_block_config=role,
        recurrent_composition_option=option,
    ).runs


def test_role_selection_cannot_be_overwritten_by_alias_or_dropped_on_import():
    from model_runtime.packages import RuntimeDefaultsError

    spec = model_package("linears/linear").runtime_defaults_spec
    for role in ("high", "low"):
        key = f"recurrent_{role}_block_config"
        with pytest.raises(RuntimeDefaultsError, match="Duplicate override"):
            spec.canonicalize_overrides(
                {key: _config().low_block_config, key.upper(): None}
            )
        with pytest.raises(RuntimeDefaultsError, match="Unknown override"):
            spec.canonicalize_overrides(
                {"decoder_" + key: _config().high_block_config}, ignore_unknown=True
            )
