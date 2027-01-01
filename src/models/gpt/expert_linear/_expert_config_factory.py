from dataclasses import dataclass

import models.gpt.expert_linear.config as config
from models._attention_experts import ProjectionFactory
from models.gpt._expert_capacity import apply_feed_forward_capacity
from models.gpt.expert_linear import _config_defaults as config_defaults
from models.gpt.expert_linear._gpt_expert_config_factory import (
    GptExpertConfigDependencies as _ExpertDependencies,
)
from models.gpt.expert_linear._gpt_expert_config_factory import (
    GptExpertConfigFactory,
)
from models.gpt.expert_linear.runtime_options import (
    ExpertsDynamicMemoryOptions,
    ExpertsLayerControllerOptions,
    ExpertsMixtureOptions,
    ExpertsRecurrentControllerOptions,
    ExpertsRouterOptions,
    ExpertsSamplerOptions,
    ExpertsSubmoduleStackOptions,
    SubmoduleStackOptions,
    TransformerAttentionOptions,
    TransformerDecoderOptions,
    TransformerFeedForwardOptions,
)


@dataclass(frozen=True)
class ExpertConfigDependencies:
    hidden_dim: int
    decoder_options: TransformerDecoderOptions | None
    attention_options: TransformerAttentionOptions | None
    feed_forward_options: TransformerFeedForwardOptions | None
    mixture_options: ExpertsMixtureOptions | None
    expert_stack_options: ExpertsSubmoduleStackOptions | None
    sampler_options: ExpertsSamplerOptions | None
    router_options: ExpertsRouterOptions | None
    router_stack_options: ExpertsSubmoduleStackOptions | None
    expert_layer_controller_options: ExpertsLayerControllerOptions | None
    expert_dynamic_memory_options: ExpertsDynamicMemoryOptions | None
    expert_recurrent_controller_options: ExpertsRecurrentControllerOptions | None
    expert_attention_use_kv_expert_models_flag: bool


class ExpertConfigFactory:
    def __init__(self, dependencies: ExpertConfigDependencies) -> None:
        self.dependencies = dependencies
        self.expert_attention_use_kv_expert_models_flag = (
            dependencies.expert_attention_use_kv_expert_models_flag
        )
        config_module = config
        self.decoder_options = config_defaults.resolve_options(
            dependencies.decoder_options,
            config_defaults.gpt_decoder_options,
            config_module,
        )
        self.attention_options = config_defaults.resolve_options(
            dependencies.attention_options,
            config_defaults.gpt_attention_options,
            config_module,
        )
        self.feed_forward_options = config_defaults.resolve_options(
            dependencies.feed_forward_options,
            config_defaults.gpt_feed_forward_options,
            config_module,
        )
        self.mixture_options = config_defaults.resolve_options(
            dependencies.mixture_options,
            config_defaults.experts_mixture_options,
            config_module,
        )
        self.expert_stack_options = config_defaults.resolve_options(
            dependencies.expert_stack_options,
            config_defaults.experts_submodule_stack_options,
            config_module,
            "expert",
        )
        self.sampler_options = config_defaults.resolve_options(
            dependencies.sampler_options,
            config_defaults.experts_sampler_options,
            config_module,
        )
        self.router_options = config_defaults.resolve_options(
            dependencies.router_options,
            config_defaults.experts_router_options,
            config_module,
        )
        self.router_stack_options = config_defaults.resolve_options(
            dependencies.router_stack_options,
            config_defaults.experts_submodule_stack_options,
            config_module,
            "router",
        )
        self.expert_layer_controller_options = (
            config_defaults.expert_layer_controller_options(
                config_module,
                dependencies.expert_layer_controller_options,
            )
        )
        self.expert_dynamic_memory_options = (
            config_defaults.expert_dynamic_memory_options(
                config_module,
                dependencies.expert_dynamic_memory_options,
            )
        )
        self.expert_recurrent_controller_options = (
            config_defaults.expert_recurrent_controller_options(
                config_module,
                dependencies.expert_recurrent_controller_options,
            )
        )

    def build_feed_forward_base_stack_config(
        self,
        feed_forward_stack_options: SubmoduleStackOptions,
    ):
        feed_forward_base_stack_config = (
            self.__expert_config_factory().build_feed_forward_base_stack_config(
                feed_forward_stack_options
            )
        )
        apply_feed_forward_capacity(
            feed_forward_base_stack_config,
            self.mixture_options.feed_forward_capacity_factor,
        )
        return feed_forward_base_stack_config

    def build_attention_config(
        self,
        *,
        batch_size: int,
        hidden_dim: int,
        sequence_length: int,
        projection_factory: ProjectionFactory,
    ):
        attention_config = self.__expert_config_factory().build_attention_config(
            batch_size=batch_size,
            hidden_dim=hidden_dim,
            sequence_length=sequence_length,
            projection_factory=projection_factory,
        )
        return attention_config

    def __expert_config_factory(self) -> GptExpertConfigFactory:
        dependencies = self.dependencies
        expert_dependencies = _ExpertDependencies(
            hidden_dim=dependencies.hidden_dim,
            decoder_options=self.decoder_options,
            attention_options=self.attention_options,
            feed_forward_options=self.feed_forward_options,
            mixture_options=self.mixture_options,
            expert_stack_options=self.expert_stack_options,
            sampler_options=self.sampler_options,
            router_options=self.router_options,
            router_stack_options=self.router_stack_options,
            expert_layer_controller_options=(self.expert_layer_controller_options),
            expert_dynamic_memory_options=self.expert_dynamic_memory_options,
            expert_recurrent_controller_options=(
                self.expert_recurrent_controller_options
            ),
            expert_attention_use_kv_expert_models_flag=(
                self.expert_attention_use_kv_expert_models_flag
            ),
        )
        return GptExpertConfigFactory(expert_dependencies)
