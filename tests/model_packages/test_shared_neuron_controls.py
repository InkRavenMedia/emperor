import json
from contextlib import ExitStack
from dataclasses import replace
from types import ModuleType

import pytest
import torch

from emperor.halting import HaltingHiddenStateModeOptions, SoftHaltingConfig
from emperor.layers import ActivationOptions
from emperor.neuron import NeuronCluster, TerminalRoutingTreeDepthOptions
from model_runtime.packages.configuration import parse_config_value
from model_runtime.packages.configuration_metadata import Section
from model_runtime.runs.checkpoints import _strict_preload_model_state
from models._cluster_config import _projection
from models._cluster_controls import (
    apply_advanced_cluster_controls,
    declare_advanced_cluster_defaults,
)
from models.catalog import model_package
from tests.model_packages.test_soft_moe_cli import cli_values


def _cluster():
    package = model_package("linears/linear")
    configuration = package.build_configuration(
        config_overrides={
            "cluster_flag": True,
            "cluster_halting_flag": True,
            "cluster_x_axis_total_neurons": 3,
            "cluster_initial_x_axis_total_neurons": 2,
            "cluster_growth_threshold": 20,
        }
    )
    return (
        configuration.hidden_dim,
        configuration.experiment_config.model_config.cluster_config,
    )


def test_shared_router_choices_build_independent_entry_and_noisy_terminal_models():
    width, original = _cluster()
    terminal = original.neuron_config.terminal_config
    connections = terminal.sampler_config.num_experts
    config = ModuleType("test_cluster_config")
    config.__annotations__ = {}
    declare_advanced_cluster_defaults(vars(config), Section(("Neuron Cluster",)))
    custom_terminal = parse_config_value(
        config,
        "CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG",
        json.dumps(
            {
                "type": "LayerStackConfig",
                "input_dim": width,
                "hidden_dim": width,
                "output_dim": connections,
                "num_layers": 2,
                "last_layer_bias_option": "LastLayerBiasOptions.DEFAULT",
                "apply_output_postprocessing_flag": False,
                "layer_config": {
                    "type": "LayerConfig",
                    "activation": "ActivationOptions.DISABLED",
                    "layer_norm_position": "LayerNormPositionOptions.DISABLED",
                    "normalization": "NormalizationOptions.RMS_NORM",
                    "dropout_probability": 0.0,
                    "layer_model_config": {
                        "type": "LinearLayerConfig",
                        "bias_flag": True,
                    },
                },
            }
        ),
    )
    entry_model = _projection(width, 2)
    updated = apply_advanced_cluster_controls(
        original,
        width,
        {
            "CLUSTER_TERMINAL_ROUTER_MODEL_CONFIG": custom_terminal,
            "CLUSTER_TERMINAL_ROUTER_ACTIVATION": ActivationOptions.GELU,
            "CLUSTER_TERMINAL_SAMPLER_NOISY_TOPK_FLAG": True,
            "CLUSTER_ENTRY_ROUTER_MODEL_CONFIG": entry_model,
        },
    )
    terminal_router = updated.neuron_config.terminal_config.sampler_config.router_config
    assert terminal_router.model_config.num_layers == 2
    assert (
        terminal_router.model_config.layer_config.activation is ActivationOptions.GELU
    )
    hidden = torch.randn(2, width)
    assert terminal_router.build().compute_logit_scores(hidden).shape == (
        2,
        connections * 2,
    )
    assert updated.entry_sampler_config.router_config.model_config is entry_model
    assert updated.entry_sampler_config.router_config.build().compute_logit_scores(
        hidden
    ).shape == (2, 2)
    assert updated.neuron_config.nucleus_config is original.neuron_config.nucleus_config


def test_shared_cluster_controls_preserve_tensor_beams_trees_growth_and_halting():
    width, original = _cluster()
    terminal = original.neuron_config.terminal_config
    top_two = replace(terminal.sampler_config, top_k=2)
    original = replace(
        original,
        neuron_config=replace(
            original.neuron_config,
            terminal_config=replace(terminal, sampler_config=top_two),
        ),
    )
    controls = {
        "CLUSTER_BEAM_WIDTH": 2,
        "CLUSTER_GROWTH_COOLDOWN_STEPS": 1,
        "CLUSTER_MAX_TOTAL_GROWTHS": 2,
        "CLUSTER_ESCAPE_DRIVEN_GROWTH_FLAG": True,
        "CLUSTER_MITOSIS_INITIALIZATION_FLAG": True,
        "CLUSTER_TERMINAL_ROUTING_TREE_DEPTH": TerminalRoutingTreeDepthOptions.TWO,
        "CLUSTER_TERMINAL_ROUTING_TREE_LEVEL_1_BRANCH_COUNT": 4,
        "CLUSTER_TERMINAL_ROUTING_TREE_LEVEL_1_TOP_K": 2,
        "CLUSTER_HALTING_OPTION": SoftHaltingConfig,
        "CLUSTER_HALTING_HIDDEN_STATE_MODE": HaltingHiddenStateModeOptions.ACCUMULATED,
    }
    updated = apply_advanced_cluster_controls(original, width, controls)
    assert updated.beam_width == 2
    assert updated.growth_cooldown_steps == 1
    assert updated.max_total_growths == 2
    assert updated.escape_driven_growth_flag and updated.mitosis_initialization_flag
    assert isinstance(updated.halting_config, SoftHaltingConfig)
    assert (
        updated.neuron_config.terminal_config.routing_tree_config.direction_top_k
        == (2,)
    )
    hidden, loss = updated.build()(torch.randn(2, width))
    assert hidden.shape == (2, width)
    assert torch.isfinite(hidden).all()
    assert torch.isfinite(loss).all()


def test_tensor_nucleus_exposes_its_processing_recurrence():
    package = model_package("linears/linear")
    configuration = package.build_configuration(
        config_overrides={
            "cluster_flag": True,
            "hidden_dim": 4,
            "stack_num_layers": 1,
            "recurrent_flag": True,
            "recurrent_max_steps": 2,
            "recurrent_initial_iterations": 1,
            "recurrent_forward_calls_before_iteration_increment": 1,
        }
    )
    cluster = package.build_model(configuration).main_model.cluster
    (neuron,) = cluster.cluster.values()
    schedule = neuron.nucleus.model.recurrent_iteration_schedule
    assert not schedule.complete
    neuron.process_signal(torch.randn(1, 4))
    assert schedule.complete


def test_shared_routing_tree_rejects_missing_direction_levels():
    width, original = _cluster()
    with pytest.raises(ValueError, match="requires positive branch and top-k"):
        apply_advanced_cluster_controls(
            original,
            width,
            {
                "CLUSTER_TERMINAL_ROUTING_TREE_DEPTH": TerminalRoutingTreeDepthOptions.THREE,
                "CLUSTER_TERMINAL_ROUTING_TREE_LEVEL_1_BRANCH_COUNT": 2,
                "CLUSTER_TERMINAL_ROUTING_TREE_LEVEL_1_TOP_K": 1,
            },
        )


def test_vit_public_controls_customize_beamed_sequence_routing():
    package = model_package("vit/linear")
    values = package.runtime_defaults_spec.parse_overrides(
        {
            "image_patch_size": 14,
            "stack_num_layers": 1,
            "cluster_flag": True,
            "cluster_routing_mode": "LEARNED",
            "cluster_x_axis_total_neurons": 2,
            "cluster_beam_width": 2,
            "cluster_terminal_top_k": 2,
            "cluster_terminal_router_num_layers": 2,
            "cluster_terminal_routing_tree_depth": "TWO",
            "cluster_terminal_routing_tree_level_1_branch_count": 4,
            "cluster_terminal_routing_tree_level_1_top_k": 2,
        }
    )
    configuration = package.build_configuration(config_overrides=values)
    cluster_config = configuration.experiment_config.encoder_config
    terminal_config = cluster_config.neuron_config.terminal_config
    assert terminal_config.sampler_config.router_config.model_config.num_layers == 2
    assert terminal_config.routing_tree_config.direction_top_k == (2,)
    model = package.build_model(configuration).eval()
    assert isinstance(model.transformer, NeuronCluster)
    assert model.transformer.beam_width == 2
    with torch.no_grad():
        result = model(torch.randn(1, 1, 28, 28))
    logits = result[0] if isinstance(result, tuple) else result
    assert logits.shape == (1, 10)
    assert torch.isfinite(logits).all()


def _vit_with_converging_beams(beam_width, **overrides):
    torch.manual_seed(520)
    package = model_package("vit/linear")
    values = package.runtime_defaults_spec.parse_overrides(
        {
            "batch_size": 4,
            "image_patch_size": 14,
            "stack_num_layers": 1,
            "cluster_flag": True,
            "cluster_routing_mode": "LEARNED",
            "cluster_x_axis_total_neurons": 2,
            "cluster_beam_width": beam_width,
            # Select every box offset so each live path reaches both sites.
            "cluster_terminal_top_k": 27,
            "cluster_max_steps": 1,
            **overrides,
        }
    )
    configuration = package.build_configuration(config_overrides=values)
    return package.build_model(configuration).eval()


def test_vit_beam_capacity_preserves_declared_recurrent_checkpoint_identity():
    recurrent = dict(
        recurrent_flag=True, recurrent_max_steps=2, recurrent_initial_iterations=2
    )
    # Original checkpoints recorded the declared input limit on both paths.
    # Grouping more live rows per visit leaves the recurrent transition unchanged.
    reference = _vit_with_converging_beams(1, **recurrent).state_dict()
    model = _vit_with_converging_beams(2, **recurrent)
    identities = [
        entry["emperor_recurrent_v1"]
        for entry in reference._metadata.values()
        if "emperor_recurrent_v1" in entry
    ]
    assert len(identities) == 2
    _strict_preload_model_state(reference, model)


@pytest.mark.parametrize("beam_width", [1, 2])
def test_vit_groups_converging_beams_in_one_attention_call_per_site(beam_width):
    model = _vit_with_converging_beams(beam_width)
    calls = {site.nucleus: [] for site in model.transformer.cluster.values()}

    def record_visit(nucleus, inputs):
        calls[nucleus].append(inputs[0].hidden.size(0))

    images = torch.randn(4, 1, 28, 28)
    with ExitStack() as hooks, torch.no_grad():
        for nucleus in calls:
            hooks.enter_context(nucleus.register_forward_pre_hook(record_visit))
        partial = model(images[:2])
        full = model(images)

    assert len(calls) == 2
    for visits in calls.values():
        assert visits == [2, 2 * beam_width, 4, 4 * beam_width]
    assert full.shape == (4, 10)
    torch.testing.assert_close(full[:2], partial)


@pytest.mark.parametrize("package_name", ["expert_linear_adaptive", "linear_adaptive"])
def test_vit_public_controls_configure_local_maturity_growth(package_name):
    package = model_package(f"vit/{package_name}")
    values = cli_values(
        package,
        """
        --image-patch-size 14 --stack-num-layers 1
        --cluster-flag true --cluster-routing-mode LEARNED
        --cluster-adaptive-router-flag true --cluster-terminal-top-k 2
        --cluster-nucleus-compression-flag true --cluster-nucleus-compression-slots 4
        --cluster-x-axis-total-neurons 10 --cluster-y-axis-total-neurons 10
        --cluster-z-axis-total-neurons 1 --cluster-initial-x-axis-total-neurons 3
        --cluster-initial-y-axis-total-neurons 3 --cluster-initial-z-axis-total-neurons 1
        --cluster-growth-local-maturity-flag true --cluster-growth-threshold 100000
        --cluster-growth-warmup-steps 20000
        --weight-option MatrixWeightsMixtureConfig --weight-option-flag true
        --weight-mixture-num-experts 4
        --recurrent-flag true --recurrent-composition-option TinyRecursiveModelRecurrentConfig
        --recurrent-answer-update-count 10 --recurrent-latent-updates-per-answer-update 2
        --recurrent-initial-iterations 2 --recurrent-iteration-increment 1
        --recurrent-no-gradient-transition-count 0
        --recurrent-smooth-iteration-growth-flag true
        --recurrent-forward-calls-before-iteration-increment 10000
        """.split(),
    )
    configuration = package.build_configuration(config_overrides=values)
    model = package.build_model(configuration)
    cluster = model.transformer
    assert isinstance(cluster, NeuronCluster)
    assert cluster.cfg.growth_local_maturity_flag is True
    assert cluster.cfg.growth_threshold == 100_000
    assert cluster.cfg.growth_warmup_steps == 20_000
    assert (cluster.x_axis_total_neurons, cluster.y_axis_total_neurons) == (10, 10)
    assert cluster.z_axis_total_neurons == 1
    assert len(cluster.cluster) == cluster.entry_sampler.sampler_config.num_experts == 9
    assert {tuple(row) for row in cluster.entry_coordinates.tolist()} == {
        (x, y, 1) for x in range(4, 7) for y in range(4, 7)
    }
    model(torch.randn(1, 1, 28, 28))
    visited = next(
        neuron for neuron in cluster.cluster.values() if neuron.routed_training_calls
    )
    schedule = visited.nucleus.processing_iteration_schedule
    assert schedule is not None
    progress = schedule.snapshot().forward_call_progress
    assert progress == int(visited.routed_training_calls)
    schedule.record_successful_forward(84_999 - progress)
    assert not schedule.complete
    schedule.record_successful_forward()
    assert schedule.complete
