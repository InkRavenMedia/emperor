from copy import deepcopy
from dataclasses import dataclass, replace
from typing import cast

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
    LayerConfig,
    LayerNormPositionOptions,
    LayerStackConfig,
)
from emperor.transformer._feed_forward.validation import FeedForwardValidator


@dataclass(frozen=True)
class SoftMoEStackBuilder:
    VALIDATOR = FeedForwardValidator

    soft_moe_config: SoftMixtureOfExpertsConfig | None
    hidden_dim: int

    def build(self, stack_config: ConfigBase) -> ConfigBase:
        template = self.soft_moe_config
        self.VALIDATOR.validate_soft_moe_template(template)
        if template is None:
            return stack_config
        if isinstance(stack_config, MixtureOfExpertsModelConfig):
            return self.__bind_expert_body(stack_config, template)
        self.VALIDATOR.validate_soft_moe_stack(stack_config)
        mixture = replace(
            deepcopy(template),
            input_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            expert_model_config=deepcopy(stack_config),
        )
        return MixtureOfExpertsModelConfig(
            input_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            stack_config=self.__outer_stack(mixture),
        )

    @classmethod
    def __bind_expert_body(
        cls,
        stack_config: MixtureOfExpertsModelConfig,
        template: SoftMixtureOfExpertsConfig,
    ) -> MixtureOfExpertsModelConfig:
        model = deepcopy(stack_config)
        stack = model.stack_config
        cls.VALIDATOR.validate_complete_expert_stack(stack)
        layer = cast(LayerConfig, cast(LayerStackConfig, stack).layer_config)
        experts = layer.layer_model_config
        cls.VALIDATOR.validate_mixture_layer(experts)
        experts = cast(MixtureOfExpertsConfig, experts)
        layer.layer_model_config = replace(
            deepcopy(template),
            input_dim=experts.input_dim,
            output_dim=experts.output_dim,
            num_experts=experts.num_experts
            if template.num_experts is None
            else template.num_experts,
            expert_model_config=experts.expert_model_config,
        )
        return model

    def __outer_stack(self, mixture: MixtureOfExpertsConfig) -> LayerStackConfig:
        layer = MixtureOfExpertsLayerConfig(
            activation=ActivationOptions.DISABLED,
            layer_norm_position=LayerNormPositionOptions.DISABLED,
            dropout_probability=0.0,
            layer_model_config=mixture,
        )
        return LayerStackConfig(
            input_dim=self.hidden_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.hidden_dim,
            num_layers=1,
            last_layer_bias_option=LastLayerBiasOptions.DEFAULT,
            apply_output_postprocessing_flag=False,
            layer_config=layer,
        )
