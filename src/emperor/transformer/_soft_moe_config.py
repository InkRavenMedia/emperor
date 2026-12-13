"""Select sequence-aware Soft MoE while retaining configured feed-forward experts."""

from copy import deepcopy
from dataclasses import replace

from emperor.config import ConfigBase
from emperor.experts import (
    MixtureOfExpertsConfig,
    MixtureOfExpertsLayerConfig,
    MixtureOfExpertsModelConfig,
    SoftMixtureOfExpertsConfig,
)
from emperor.layers import (
    ActivationOptions,
    LastLayerBiasOptions,
    LayerNormPositionOptions,
    LayerStackConfig,
)


def build_soft_moe_stack(
    stack_config: ConfigBase,
    soft_moe_config: SoftMixtureOfExpertsConfig | None,
    hidden_dim: int,
) -> ConfigBase:
    if soft_moe_config is None:
        return stack_config
    return _build_mixture_model_config(stack_config, soft_moe_config, hidden_dim)


def _build_mixture_model_config(
    stack_config: ConfigBase,
    soft_moe_config: object,
    hidden_dim: int,
) -> MixtureOfExpertsModelConfig:
    if not isinstance(soft_moe_config, SoftMixtureOfExpertsConfig):
        raise TypeError(
            "Feed-forward soft_moe_config must be a SoftMixtureOfExpertsConfig."
        )
    if isinstance(stack_config, MixtureOfExpertsModelConfig):
        model = deepcopy(stack_config)
        stack = model.stack_config
        if stack is None or stack.layer_config is None:
            raise ValueError("Soft MoE requires a complete expert stack.")
        layer = stack.layer_config
        experts = layer.layer_model_config
        if not isinstance(experts, MixtureOfExpertsConfig):
            raise ValueError("Soft MoE requires a mixture of experts layer.")
        layer.layer_model_config = _bind_soft_template(soft_moe_config, experts)
        return model
    if not isinstance(stack_config, LayerStackConfig):
        raise ValueError(
            "Soft MoE requires a direct feed-forward stack without recurrent wrappers."
        )
    mixture_config = replace(
        deepcopy(soft_moe_config),
        input_dim=hidden_dim,
        output_dim=hidden_dim,
        expert_model_config=deepcopy(stack_config),
    )
    outer_stack_config = _build_outer_mixture_stack(mixture_config, hidden_dim)
    return MixtureOfExpertsModelConfig(
        input_dim=hidden_dim, output_dim=hidden_dim, stack_config=outer_stack_config
    )


def _build_outer_mixture_stack(
    mixture_config: MixtureOfExpertsConfig, hidden_dim: int
) -> LayerStackConfig:
    outer_layer_config = MixtureOfExpertsLayerConfig(
        activation=ActivationOptions.DISABLED,
        layer_norm_position=LayerNormPositionOptions.DISABLED,
        dropout_probability=0.0,
        layer_model_config=mixture_config,
    )
    return LayerStackConfig(
        input_dim=hidden_dim,
        hidden_dim=hidden_dim,
        output_dim=hidden_dim,
        num_layers=1,
        last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
        apply_output_postprocessing_flag=False,
        layer_config=outer_layer_config,
    )


def _bind_soft_template(
    template: SoftMixtureOfExpertsConfig, experts: MixtureOfExpertsConfig
) -> SoftMixtureOfExpertsConfig:
    """Use the component's expert body while keeping the slot scorer independent."""
    return replace(
        deepcopy(template),
        input_dim=experts.input_dim,
        output_dim=experts.output_dim,
        num_experts=experts.num_experts
        if template.num_experts is None
        else template.num_experts,
        expert_model_config=experts.expert_model_config,
    )
