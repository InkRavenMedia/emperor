"""Public sequence scans, graph updates and particle paths with package stacks."""

import pytest
import torch

import emperor.layers as layers
from emperor.layers import EvolvingGraphRecurrentConfig, SegmentMemoryRecurrentConfig
from model_runtime.inspection import configuration_schema
from models.catalog import discover_model_packages, model_package
from tests.model_packages.test_recurrent_reasoning import verify_package_variant


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
@pytest.mark.parametrize(
    "method, families",
    [
        (SegmentMemoryRecurrentConfig, {"bert", "gpt", "mlp_mixer", "vit"}),
        (EvolvingGraphRecurrentConfig, {"bert", "mlp_mixer", "vit"}),
    ],
)
def test_sequence_reasoning_contracts(name, method, families):
    torch.manual_seed(1973)
    family = name.split("/")[0]
    package = model_package(name)
    if family not in families:
        schema = {f.key: f for f in configuration_schema(package).fields}
        assert method.__name__ not in schema["RECURRENT_COMPOSITION_OPTION"].choices
        return
    if method is SegmentMemoryRecurrentConfig:
        template = method(segment_length=2, memory_slots=1)
        calls = 3 if family == "vit" else 2
    else:
        template = method(edge_dim=4, edge_slots=2)
        calls = 1
    verify_package_variant(package, template, calls_per_step=calls)


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
def test_particle_eval_uses_the_package_block_for_every_proposal(name):
    from emperor.layers import GuidedParticlesRecurrentConfig

    package = model_package(name)
    if name.startswith(("gpt/", "transformer/")):
        schema = {f.key: f for f in configuration_schema(package).fields}
        assert (
            "GuidedParticlesRecurrentConfig"
            not in schema["RECURRENT_COMPOSITION_OPTION"].choices
        )
        return
    torch.manual_seed(319)
    template = GuidedParticlesRecurrentConfig(
        particle_count=2, latent_updates_per_answer=1, resampling_threshold=0.0
    )
    owner = verify_package_variant(package, template, calls_per_step=4)
    assert owner.cfg.resampling_threshold == 0.0


def test_preflight_bounds_graph_workspace_and_particle_calls():
    from emperor.layers import GuidedParticlesRecurrentConfig
    from model_runtime.inspection import InspectionError
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    package = model_package("bert/linear")

    def estimate(template):
        return preflight_inspection_configuration(
            package,
            dict(
                input_dim=16,
                output_dim=16,
                hidden_dim=8,
                sequence_length=4,
                batch_size=2,
                recurrent_flag=True,
                recurrent_max_steps=2,
                recurrent_initial_iterations=2,
                recurrent_composition_option=type(template),
                recurrent_variant_config=template,
            ),
            package.default_preset,
        )

    graph = estimate(EvolvingGraphRecurrentConfig(edge_slots=2, edge_dim=4))
    assert graph < estimate(EvolvingGraphRecurrentConfig(edge_slots=3, edge_dim=4))
    with pytest.raises(InspectionError, match="referral"):
        estimate(EvolvingGraphRecurrentConfig(edge_slots=4, max_referral_elements=128))
    with pytest.raises(InspectionError, match="(calls|particle)"):
        estimate(
            GuidedParticlesRecurrentConfig(
                particle_count=64, latent_updates_per_answer=64
            )
        )
    with pytest.raises(InspectionError, match="particle"):
        estimate(
            GuidedParticlesRecurrentConfig(particle_count=8, max_particle_elements=256)
        )
    with pytest.raises(InspectionError, match="augmented segment"):
        estimate(SegmentMemoryRecurrentConfig(memory_slots=3, max_segment_tokens=7))


@pytest.mark.parametrize("name", [p.catalog_key for p in discover_model_packages()])
def test_synchrony_selected_processor_and_learned_roles(name):
    from emperor.layers import SynchronyRecurrentConfig

    package = model_package(name)
    if name.startswith(("gpt/", "transformer/")):
        schema = {f.key: f for f in configuration_schema(package).fields}
        assert (
            "SynchronyRecurrentConfig"
            not in schema["RECURRENT_COMPOSITION_OPTION"].choices
        )
        return
    torch.manual_seed(476)
    template = SynchronyRecurrentConfig(
        history_length=3,
        neuron_hidden_dim=4,
        action_neurons=2,
        output_neurons=2,
    )
    owner = verify_package_variant(package, template)
    assert owner.step.initial_history.shape == (owner.output_dim, 3)
    for part in (owner.step.action, owner.step.neurons, owner.step.readout):
        assert any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters()
        )


@pytest.mark.parametrize(
    "method,settings,detail",
    [
        (
            "EvolvingGraphRecurrentConfig",
            dict(edge_slots=8, edge_dim=32, max_referral_elements=49152),
            "referral",
        ),
        (
            "GuidedParticlesRecurrentConfig",
            dict(particle_count=2, latent_updates_per_answer=1, max_proposal_calls=4),
            "calls",
        ),
        (
            "FlowReasoningRecurrentConfig",
            dict(belief_updates_per_interval=3, max_denoiser_calls=4),
            "calls",
        ),
    ],
)
def test_preflight_observes_inner_budgets_even_below_system_limits(
    method, settings, detail
):
    from model_runtime.inspection import InspectionError
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    package = model_package("bert/linear")
    variant = getattr(layers, method)
    with pytest.raises(InspectionError, match=detail):
        preflight_inspection_configuration(
            package,
            dict(
                input_dim=16,
                output_dim=16,
                hidden_dim=8,
                submodule_dim=8,
                sequence_length=8,
                batch_size=4,
                recurrent_flag=True,
                recurrent_max_steps=2,
                recurrent_initial_iterations=2,
                recurrent_composition_option=variant,
                recurrent_variant_config=variant(**settings),
            ),
            package.default_preset,
        )


@pytest.mark.parametrize(
    "name, length", [("bert/linear", 4), ("vit/linear", 5), ("mlp_mixer/linear", 4)]
)
def test_population_budget_uses_state_width_and_real_site_count(name, length):
    from emperor.layers import GuidedParticlesRecurrentConfig
    from model_runtime.inspection import InspectionError
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    package = model_package(name)
    args = dict(
        hidden_dim=8,
        batch_size=2,
        recurrent_flag=True,
        recurrent_max_steps=2,
        recurrent_initial_iterations=2,
        recurrent_composition_option=GuidedParticlesRecurrentConfig,
    )
    if name.startswith("bert/"):
        args.update(
            input_dim=16, output_dim=16, sequence_length=length, submodule_dim=512
        )
    else:
        args.update(image_height=8, image_patch_size=4, input_channels=1)
    exact = 2 * 2 * 2 * length * 8

    def estimate(budget):
        return preflight_inspection_configuration(
            package,
            {
                **args,
                "recurrent_variant_config": GuidedParticlesRecurrentConfig(
                    particle_count=2,
                    latent_updates_per_answer=1,
                    max_proposal_calls=8,
                    max_particle_elements=budget,
                ),
            },
            package.default_preset,
        )

    assert estimate(exact) > 0
    with pytest.raises(InspectionError, match="particle"):
        estimate(exact - 1)


@pytest.mark.parametrize(
    "enabled,initial,window,expected",
    [
        (True, 3, 1, 8),
        (True, 3, 2, 10),
        (True, 3, 3, 12),
        (True, 3, None, 8),
        (True, 4, 3, 8),
        (False, 3, 3, 8),
    ],
)
def test_inspection_charges_unshared_gradient_suffixes(
    enabled, initial, window, expected
):
    from dataclasses import replace

    from model_runtime.inspection import InspectionError
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    package = model_package("bert/linear")
    overrides = dict(
        input_dim=16,
        output_dim=16,
        batch_size=2,
        hidden_dim=8,
        sequence_length=4,
        recurrent_flag=True,
        recurrent_initial_iterations=initial,
        recurrent_max_steps=4,
        recurrent_smooth_iteration_growth_flag=enabled,
        recurrent_iteration_increment=1,
        recurrent_forward_calls_before_iteration_increment=4,
        recurrent_composition_option=SegmentMemoryRecurrentConfig,
        recurrent_variant_config=SegmentMemoryRecurrentConfig(
            segment_length=2, memory_slots=1
        ),
    )
    if window is None:
        overrides["recurrent_no_gradient_transition_count"] = 0
    else:
        overrides["recurrent_gradient_transition_count"] = window

    def estimate(limit):
        limits = replace(
            package.inspection_construction_limits, maximum_recurrent_steps=limit
        )
        limited = replace(package, inspection_construction_limits=limits)
        return preflight_inspection_configuration(
            limited, overrides, package.default_preset
        )

    assert estimate(expected) > 0
    with pytest.raises(InspectionError, match="calls"):
        estimate(expected - 1)


def test_private_segment_positions_are_bounded_by_inspection_limits():
    from model_runtime.inspection import InspectionError
    from model_runtime.inspection.preflight import preflight_inspection_configuration

    package = model_package("bert/linear")
    maximum = package.inspection_construction_limits.maximum_sequence_length
    template = SegmentMemoryRecurrentConfig(
        segment_length=2, memory_slots=maximum, max_segment_tokens=3 * maximum
    )
    overrides = dict(
        input_dim=16,
        output_dim=16,
        hidden_dim=8,
        batch_size=2,
        sequence_length=4,
        recurrent_flag=True,
        recurrent_composition_option=type(template),
        recurrent_variant_config=template,
    )
    with pytest.raises(InspectionError, match="segment"):
        preflight_inspection_configuration(package, overrides, package.default_preset)


@pytest.mark.parametrize(
    "name", ["bert/linear", "vit/linear", "mlp_mixer/linear", "gpt/linear"]
)
def test_compression_controls_require_a_compatible_reasoning_method(name):
    fields = {f.key: f for f in configuration_schema(model_package(name)).fields}
    choices = set(fields["RECURRENT_COMPOSITION_OPTION"].choices)
    incompatible = {
        "GlobalWorkspaceRecurrentConfig",
        "SegmentMemoryRecurrentConfig",
        "LatentProgramRecurrentConfig",
        "CallStackRecurrentConfig",
        "AppendOnlyThoughtRecurrentConfig",
        "DenoisedBlocksRecurrentConfig",
        "PredictiveCorrectionRecurrentConfig",
    }
    compression = [
        f for f in fields.values() if f.key.startswith("RECURRENT_COMPRESSION_")
    ]
    assert compression
    for field in compression:
        conditions = {c.key: set(c.values) for c in field.applicable_when}
        assert (
            conditions.get("RECURRENT_COMPOSITION_OPTION") == choices - incompatible
        ), field.key
        assert conditions["RECURRENT_FLAG"] == {True}
