"""Public selection and stack substitution for latent reasoning variants."""

from copy import deepcopy

import pytest
import torch

from emperor.layers import MultiRateRecurrentConfig
from model_runtime.inspection import configuration_schema
from model_runtime.packages.configuration import serialize_config_value
from models.catalog import discover_model_packages, model_package
from tests.model_packages.test_recurrent_role_overrides import pointwise
from tests.model_packages.test_recurrent_variants import (
    SEQUENCES,
    cli_values,
    experiment_configuration,
    inputs_for,
    run_model,
)


def select_variant(package, template, **controls):
    selector = type(template).__name__
    args = [
        "--recurrent-flag",
        "true",
        "--recurrent-composition-option",
        selector,
        "--recurrent-max-steps",
        "2",
        "--recurrent-initial-iterations",
        "2",
        "--recurrent-variant-config",
        serialize_config_value(template),
    ]
    options = cli_values(
        package, args, preset=package.preset_name(package.default_preset)
    )
    assert options["recurrent_variant_config"] == template
    options.update(controls)
    family = package.catalog_key.split("/")[0]
    return experiment_configuration(package, family, options)


def run_package(package, config, model):
    name = package.catalog_key
    family = name.split("/")[0]
    if family == "transformer":
        tokens = inputs_for(name)
        result = model(tokens, tokens)
        return result[0] if isinstance(result, tuple) else result
    inputs = (
        inputs_for(name) if family in SEQUENCES else torch.randn(2, config.input_dim)
    )
    return run_model(model, name, inputs)[0]


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
def test_multirate_cli_honors_the_selected_package_and_its_gradient_path(name):
    torch.manual_seed(38)
    package = model_package(name)
    template = MultiRateRecurrentConfig(minimum_rate=0.25, jitter_factor=1.0)
    schema = {f.key: f for f in configuration_schema(package).fields}
    assert type(template).__name__ in schema["RECURRENT_COMPOSITION_OPTION"].choices
    variant_field = schema["RECURRENT_VARIANT_CONFIG"]
    assert variant_field.value_type == "json" and variant_field.nullable
    config = select_variant(package, template)
    model = package.build_model(config).eval()
    owners = [m for m in model.modules() if type(m) is template.registry_owner()]
    assert len(owners) == (2 if name.startswith("transformer/") else 1)
    assert all(m.cfg.minimum_rate == 0.25 for m in owners)
    outputs = run_package(package, config, model)
    assert torch.isfinite(outputs).all()
    outputs.square().mean().backward()
    for owner in owners:
        grads = [p.grad for p in owner.block_model.parameters() if p.grad is not None]
        assert grads and all(g.isfinite().all() for g in grads)
        assert any(g.count_nonzero() for g in grads)
    restored = package.build_model(config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)


def test_custom_template_is_isolated_and_package_fields_have_a_single_owner():
    package = model_package("linears/linear")
    template = MultiRateRecurrentConfig(block_config=pointwise())
    original = deepcopy(template)
    config = select_variant(package, template)
    model = package.build_model(config)
    owner = next(m for m in model.modules() if type(m) is template.registry_owner())
    assert owner.cfg.block_config == original.block_config
    assert template == original
    with pytest.raises(ValueError, match="max_steps"):
        select_variant(package, MultiRateRecurrentConfig(max_steps=9))
    with pytest.raises(ValueError, match="recurrent_variant_config"):
        select_variant(package, template, recurrent_flag=False)


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
def test_fixed_point_template_is_available_only_for_full_context_stages(name):
    from emperor.layers import DampedFixedPointSolverConfig, FixedPointRecurrentConfig

    package = model_package(name)
    schema = {f.key: f for f in configuration_schema(package).fields}
    choices = schema["RECURRENT_COMPOSITION_OPTION"].choices
    if name.startswith(("gpt/", "transformer/")):
        assert "FixedPointRecurrentConfig" not in choices
        return
    assert "FixedPointRecurrentConfig" in choices
    template = FixedPointRecurrentConfig(
        solver_config=DampedFixedPointSolverConfig(tolerance=0.0, damping=0.75)
    )
    config = select_variant(package, template)
    model = package.build_model(config).eval()
    owner = next(m for m in model.modules() if type(m) is template.registry_owner())
    assert owner.step.solver.initial_damping == 0.75
    calls = []
    with owner.block_model.register_forward_hook(lambda *_: calls.append(1)):
        outputs = run_package(package, config, model)
    assert len(calls) == 2 and torch.isfinite(outputs).all()
    outputs.square().sum().backward()
    assert any(
        p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
        for p in owner.block_model.parameters()
    )
    package.build_model(config).load_state_dict(model.state_dict(), strict=True)


def test_budgets_nested_override_before_building_the_model():
    from dataclasses import replace

    from model_runtime.inspection import InspectionError
    from model_runtime.inspection.preflight import preflight_inspection_configuration
    from tests.model_packages.test_recurrent_role_overrides import stack

    package = model_package("linears/linear")

    def estimate(hidden):
        return preflight_inspection_configuration(
            package,
            dict(
                recurrent_flag=True,
                recurrent_composition_option=MultiRateRecurrentConfig,
                recurrent_variant_config=MultiRateRecurrentConfig(
                    block_config=replace(stack(), hidden_dim=hidden)
                ),
                hidden_dim=4,
                input_dim=3,
                output_dim=5,
                stack_num_layers=1,
                submodule_stack_hidden_dim=4,
                submodule_stack_num_layers=2,
            ),
            package.default_preset,
        )

    assert estimate(1024) > estimate(4)
    with pytest.raises(InspectionError, match="hidden_dim"):
        estimate(10**9)


def verify_package_variant(package, template, *, calls_per_step=1, **options):
    name = type(template).__name__
    schema = {f.key: f for f in configuration_schema(package).fields}
    assert name in schema["RECURRENT_COMPOSITION_OPTION"].choices
    config = select_variant(package, template, **options)
    model = package.build_model(config).eval()
    owner = next(m for m in model.modules() if type(m) is template.registry_owner())
    calls = []
    with owner.block_model.register_forward_hook(lambda *_: calls.append(1)):
        outputs = run_package(package, config, model)
    assert len(calls) == 2 * calls_per_step and torch.isfinite(outputs).all()
    outputs.square().sum().backward()
    gradients = [p.grad for p in owner.block_model.parameters() if p.grad is not None]
    assert gradients and all(g.isfinite().all() for g in gradients)
    assert any(g.count_nonzero() for g in gradients)
    restored = package.build_model(config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    return owner


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
@pytest.mark.parametrize("method", ["workspace", "energy"])
def test_full_context_package_variants(name, method):
    from emperor.layers import (
        EnergyDescentRecurrentConfig,
        GlobalWorkspaceRecurrentConfig,
    )

    torch.manual_seed(931)
    package = model_package(name)
    if method == "workspace":
        template = GlobalWorkspaceRecurrentConfig(workspace_slots=2)
    else:
        template = EnergyDescentRecurrentConfig(step_size=0.2)
    if name.startswith(("gpt/", "transformer/")):
        schema = {f.key: f for f in configuration_schema(package).fields}
        assert (
            type(template).__name__
            not in schema["RECURRENT_COMPOSITION_OPTION"].choices
        )
        return
    verify_package_variant(package, template)


@pytest.mark.parametrize(
    "option", ["LINEAR", "LINEAR_STACK", "ADAPTIVE_LINEAR", "ADAPTIVE_LINEAR_STACK"]
)
def test_workspace_uses_the_selected_writer_and_reader_presets(option):
    from emperor.layers import GlobalWorkspaceRecurrentConfig
    from models._recurrent_projection import (
        RecurrentProjectionModelConfig,
        RecurrentProjectionModelOptions,
    )

    torch.manual_seed(812)
    role = RecurrentProjectionModelConfig(
        model_option=RecurrentProjectionModelOptions[option],
        stack_num_layers=2 if option.endswith("STACK") else None,
        generator_hidden_dim=11 if "ADAPTIVE" in option else None,
    )
    template = GlobalWorkspaceRecurrentConfig(
        workspace_slots=2, write_config=role, read_config=role
    )
    owner = verify_package_variant(model_package("linears/linear"), template)
    assert owner.cfg.write_config == role
    assert owner.step.write_value_model.model is not owner.step.read_value_model.model
    for model in (
        owner.step.write_value_model.model,
        owner.step.read_value_model.model,
    ):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()
        )


@pytest.mark.parametrize(
    "name",
    [
        p.catalog_key
        for p in discover_model_packages()
        if p.catalog_key.startswith("bert/")
    ],
)
def test_flow_reuses_the_real_bert_mlm_decoder_with_independent_clocks(name):
    from emperor.layers import FlowReasoningRecurrentConfig

    torch.manual_seed(312)
    package = model_package(name)
    template = FlowReasoningRecurrentConfig(belief_updates_per_interval=3)
    config = select_variant(package, template)
    model = package.build_model(config).eval()
    owner = model.transformer
    assert type(owner) is template.registry_owner()
    assert (
        owner.step.solution_head is None
        and owner.cfg.solution_classes == config.output_dim
    )
    assert template.solution_classes is None and not template.use_package_decoder_flag
    calls, decodes = [], []
    with (
        owner.block_model.register_forward_hook(lambda *_: calls.append(1)),
        model.mlm_decoder.register_forward_hook(
            lambda m, args, outputs: decodes.append(outputs)
        ),
    ):
        outputs = run_package(package, config, model)
    assert len(calls) == 6 and len(decodes) == 7
    torch.testing.assert_close(decodes[-1], decodes[-2])
    outputs.square().sum().backward()
    for module in (
        owner.block_model,
        owner.step.field_projection,
        owner.step.belief_projection,
        model.mlm_decoder,
    ):
        assert any(
            p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum() > 0
            for p in module.parameters()
        )
    restored = package.build_model(config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    seed = torch.get_rng_state()
    expected = run_package(package, config, model)
    torch.set_rng_state(seed)
    torch.testing.assert_close(run_package(package, config, restored), expected)
    with pytest.raises(ValueError, match="solution_classes"):
        package.build_model(
            select_variant(package, FlowReasoningRecurrentConfig(solution_classes=3))
        )


def test_inspection_bounds_extra_head_workspace_and_flow_costs():
    from emperor.layers import (
        EnergyDescentRecurrentConfig,
        FlowReasoningRecurrentConfig,
        GlobalWorkspaceRecurrentConfig,
    )
    from model_runtime.inspection import InspectionError
    from model_runtime.inspection.preflight import preflight_inspection_configuration
    from models._recurrent_projection import (
        RecurrentProjectionModelConfig,
        RecurrentProjectionModelOptions,
    )

    def estimate(template, package_key="linears/linear"):
        package = model_package(package_key)
        return preflight_inspection_configuration(
            package,
            dict(
                recurrent_flag=True,
                recurrent_max_steps=2,
                recurrent_initial_iterations=2,
                recurrent_composition_option=type(template),
                recurrent_variant_config=template,
            ),
            package.default_preset,
        )

    small = estimate(GlobalWorkspaceRecurrentConfig(workspace_slots=2))
    assert estimate(GlobalWorkspaceRecurrentConfig(workspace_slots=1024)) > small
    assert small > estimate(
        GlobalWorkspaceRecurrentConfig(workspace_slots=2, gated_workspace_flag=False)
    )
    assert estimate(EnergyDescentRecurrentConfig()) > estimate(
        MultiRateRecurrentConfig()
    )
    with pytest.raises(InspectionError, match="workspace_slots"):
        estimate(GlobalWorkspaceRecurrentConfig(workspace_slots=10**9))
    head = RecurrentProjectionModelConfig(
        model_option=RecurrentProjectionModelOptions.ADAPTIVE_LINEAR,
        generator_hidden_dim=10**9,
    )
    with pytest.raises(InspectionError, match="generator_hidden_dim"):
        estimate(EnergyDescentRecurrentConfig(energy_head_config=head))
    with pytest.raises(InspectionError, match="(?i)(transition|belief|calls)"):
        estimate(
            FlowReasoningRecurrentConfig(belief_updates_per_interval=3000),
            "bert/linear",
        )


@pytest.mark.parametrize(
    "name", [package.catalog_key for package in discover_model_packages()]
)
def test_halt_and_smooth_controls_are_limited_to_complete_answer_events(name):
    fields = {f.key: f for f in configuration_schema(model_package(name)).fields}
    early = {
        "MultiRateRecurrentConfig",
        "GlobalWorkspaceRecurrentConfig",
        "EnergyDescentRecurrentConfig",
        "SegmentMemoryRecurrentConfig",
        "EvolvingGraphRecurrentConfig",
        "SynchronyRecurrentConfig",
        "LatentTreeRecurrentConfig",
        "PredictiveCorrectionRecurrentConfig",
    }
    choices = set(fields["RECURRENT_COMPOSITION_OPTION"].choices)
    standard = {
        "RecurrentLayerConfig",
        "HierarchicalReasoningModelRecurrentConfig",
        "TinyRecursiveModelRecurrentConfig",
    }
    if name.startswith("transformer/"):
        # Translation already limits all sites to options with full answers.
        assert choices <= early | standard
        return
    for key in fields:
        if key.startswith("RECURRENT_HALTING_") or key in {
            "RECURRENT_STACK_HALTING_FLAG",
            "RECURRENT_SMOOTH_ITERATION_GROWTH_FLAG",
            "RECURRENT_MIN_STEPS",
            "RECURRENT_PONDER_COST_WEIGHT",
        }:
            conditions = {c.key: set(c.values) for c in fields[key].applicable_when}
            assert conditions.get(
                "RECURRENT_COMPOSITION_OPTION"
            ) == choices.intersection(early | standard), key
    if "RECURRENT_MEMORY_FLAG" in fields:
        memory_choices = {
            c.key: set(c.values)
            for c in fields["RECURRENT_MEMORY_FLAG"].applicable_when
        }
        incompatible = {
            "FixedPointRecurrentConfig",
            "GuidedParticlesRecurrentConfig",
            "CallStackRecurrentConfig",
            "LatentTreeRecurrentConfig",
            "PredictiveCorrectionRecurrentConfig",
        }
        assert (
            memory_choices.get("RECURRENT_COMPOSITION_OPTION") == choices - incompatible
        )
    if "DECODER_TOKEN_KL_THRESHOLD" in fields:
        stopping = {
            c.key: set(c.values)
            for c in fields["DECODER_TOKEN_KL_THRESHOLD"].applicable_when
        }
        assert stopping.get("RECURRENT_COMPOSITION_OPTION") == standard | {
            "MultiRateRecurrentConfig"
        }
