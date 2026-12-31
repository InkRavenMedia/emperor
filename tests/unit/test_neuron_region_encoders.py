"""A small, runnable ViT example. Call square_ring_config().build() on CPU."""

from collections import Counter
from dataclasses import replace
from itertools import product

import torch

from emperor.augmentations.adaptive_parameters import MatrixWeightsMixtureConfig
from emperor.config import ModelConfig
from emperor.experts import SoftMixtureOfExpertsConfig
from emperor.halting import StickBreakingConfig
from emperor.layers import (
    LayerStack,
    RecurrentLayerConfig,
    TinyRecursiveModelRecurrentConfig,
)
from emperor.neuron import Neuron, NeuronClusterConfig, NeuronRegionConfig
from emperor.transformer import TransformerEncoderLayerState
from models.catalog import model_package

PACKAGE = model_package("vit/expert_linear_adaptive")


def vit_config(experts: int, **overrides: object) -> ModelConfig:
    options = dict(
        batch_size=2,
        image_patch_size=14,
        hidden_dim=8,
        stack_num_layers=2,
        attention_option="SelfAttentionConfig",
        expert_option="SoftMixtureOfExpertsConfig",
        soft_moe_num_experts=experts,
        soft_moe_slots_per_expert=1,
        ff_num_layers=1,
        cluster_flag=True,
        cluster_routing_mode="LEARNED",
        cluster_terminal_top_k=1,
        cluster_halting_flag=True,
    )
    values = PACKAGE.runtime_defaults_spec.parse_overrides(options | overrides)
    return PACKAGE.build_configuration(config_overrides=values)


def encoder_template(experts: int, **overrides: object) -> NeuronClusterConfig:
    return vit_config(experts, **overrides).experiment_config.encoder_config


def square_ring_config() -> NeuronClusterConfig:
    core = encoder_template(experts=4)
    recurrence = dict(
        recurrent_flag=True,
        recurrent_initial_iterations=2,
        recurrent_stack_halting_flag=True,
        recurrent_min_steps=1,
    )
    ring_a = encoder_template(experts=6, recurrent_max_steps=5, **recurrence)
    ring_b = encoder_template(experts=8, recurrent_max_steps=10, **recurrence)
    ring_d = encoder_template(
        experts=10,
        recurrent_composition_option="TinyRecursiveModelRecurrentConfig",
        recurrent_answer_update_count=5,
        recurrent_latent_updates_per_answer_update=2,
        recurrent_no_gradient_transition_count=0,
        **recurrence,
    )
    ring_e = encoder_template(
        experts=12, stack_num_layers=3, recurrent_max_steps=12, **recurrence
    )
    # Smaller boxes win overlaps. Each successive box adds one ring.
    return replace(
        core,
        x_axis_total_neurons=11,
        y_axis_total_neurons=11,
        z_axis_total_neurons=1,
        initial_x_axis_total_neurons=3,
        initial_y_axis_total_neurons=3,
        growth_threshold=100,
        max_steps=5,
        nucleus_regions=tuple(
            NeuronRegionConfig(
                minimum=(low, low, 1),
                maximum=(12 - low, 12 - low, 1),
                nucleus_config=template.neuron_config.nucleus_config,
            )
            for low, template in zip(
                (5, 4, 3, 2, 1), (core, ring_a, ring_b, ring_d, ring_e), strict=True
            )
        ),
    )


def expert_counts(neuron: Neuron) -> set[int]:
    mixture = SoftMixtureOfExpertsConfig().registry_owner()
    return {m.num_experts for m in neuron.nucleus.modules() if isinstance(m, mixture)}


def test_four_rings_cover_the_capacity_without_allocating_outer_neurons():
    cfg = square_ring_config()
    sizes = Counter()
    for x, y in product(range(1, 12), repeat=2):
        index = next(
            i
            for i, region in enumerate(cfg.nucleus_regions)
            if region.contains((x, y, 1))
        )
        assert index == max(0, abs(x - 6) - 1, abs(y - 6) - 1)
        sizes[index] += 1
    assert sizes == {0: 9, 1: 16, 2: 24, 3: 32, 4: 40}


@torch.no_grad()
def test_square_ring_encoder_growth_and_visits() -> None:
    config = replace(square_ring_config(), escape_driven_growth_flag=True)
    cluster = config.build()
    core = tuple(cluster.cluster.values())
    assert len(core) == len(cluster.entry_coordinates) == 9
    assert cluster.entry_sampler_config.top_k == 1
    assert isinstance(config.halting_config, StickBreakingConfig)
    for neuron in core:
        assert isinstance(neuron.nucleus.model, LayerStack)
        assert len(neuron.nucleus.model.layers) == 2
        assert expert_counts(neuron) == {4}

    state = TransformerEncoderLayerState(hidden=torch.randn(1, 5, 8))
    for x, experts, maximum, composition in (
        (4, 6, 5, RecurrentLayerConfig),
        (3, 8, 10, RecurrentLayerConfig),
        (2, 10, 5, TinyRecursiveModelRecurrentConfig),
        (1, 12, 12, RecurrentLayerConfig),
    ):
        # Simulate previous visits and escapes for growth along one radius.
        parent = cluster.cluster[f"neuron_{x + 1}_6_1"]
        parent.batch_counter.fill_(config.growth_threshold)
        cluster.escape_counts[x - 1, 5, 0] = 100
        assert cluster(state).hidden.shape == state.hidden.shape
        child = cluster.cluster[f"neuron_{x}_6_1"]
        model = child.nucleus.model
        assert type(model.cfg) is composition
        assert isinstance(model.cfg.halting_config, StickBreakingConfig)
        assert len(model.step.block_model.layers) == (3 if x == 1 else 2)
        assert expert_counts(child) == {experts}
        schedule = child.nucleus.processing_iteration_schedule
        assert (schedule.active_iterations, schedule.maximum_iterations) == (2, maximum)
        if composition is TinyRecursiveModelRecurrentConfig:
            assert schedule.iteration_unit == "answer_cycle"
            assert model.cfg.latent_updates_per_answer_update == 2
        assert child(state).hidden.shape == state.hidden.shape
    assert tuple(cluster.cluster.values())[:9] == core


@torch.no_grad()
def test_vit_regions_vary_adaptive_weights_with_the_same_encoder_and_experts() -> None:
    options = dict(
        experts=4,
        cluster_x_axis_total_neurons=2,
        weight_option_flag=True,
        weight_option="MatrixWeightsMixtureConfig",
    )
    small = encoder_template(weight_mixture_num_experts=2, **options)
    config = vit_config(weight_mixture_num_experts=6, **options)
    config.experiment_config.encoder_config.nucleus_regions = (
        NeuronRegionConfig(
            minimum=(1, 1, 1),
            maximum=(1, 1, 1),
            nucleus_config=small.neuron_config.nucleus_config,
        ),
    )
    classifier = PACKAGE.build_model(config).eval()
    mixture = MatrixWeightsMixtureConfig().registry_owner()
    for x, size in ((1, 2), (2, 6)):
        neuron = classifier.transformer.cluster[f"neuron_{x}_1_1"]
        assert len(neuron.nucleus.model.layers) == 2
        assert expert_counts(neuron) == {4}
        banks = [
            m.parameter_bank for m in neuron.nucleus.modules() if isinstance(m, mixture)
        ]
        assert {bank.shape[0] for bank in banks} == {size}
    output = classifier(torch.randn(2, 1, 28, 28))
    logits = output[0] if isinstance(output, tuple) else output
    assert logits.shape == (2, 10) and logits.isfinite().all()
