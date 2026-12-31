"""A small, runnable ViT example. Call square_ring_config().build() on CPU."""

from emperor.config import ModelConfig
from emperor.neuron import NeuronClusterConfig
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
