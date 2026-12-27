from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from emperor.attention._config import MultiHeadAttentionConfig
from emperor.attention._variants.mixture.config_validation import (
    MixtureAttentionConfigValidator,
)
from emperor.config import optional_field

if TYPE_CHECKING:
    from emperor.experts import (
        SoftMixtureOfExpertsConfig,
        SparseTopKMixtureOfExpertsConfig,
    )


class MixtureAttentionConfig(MultiHeadAttentionConfig):
    VALIDATOR = MixtureAttentionConfigValidator

    @property
    def expert_branch_count(self) -> int:
        raise NotImplementedError

    @property
    def kv_has_expert_axis(self) -> bool:
        return False


@dataclass
class SparseTopKAttentionConfig(MixtureAttentionConfig):
    experts_config: "SparseTopKMixtureOfExpertsConfig | None" = optional_field(
        "Indexed query and output projections. Causal attention requires capacity_factor=0."
    )
    use_kv_expert_models_flag: bool | None = optional_field(
        "Route keys and values through the selected experts. Omission uses shared projections."
    )

    @property
    def expert_branch_count(self) -> int:
        experts = self.experts_config
        self.VALIDATOR.validate_expert_config(experts, "Sparse")
        return cast(
            int, cast("SparseTopKMixtureOfExpertsConfig", experts).routing_width
        )

    @property
    def kv_has_expert_axis(self) -> bool:
        return self.use_kv_expert_models_flag is True

    @staticmethod
    def projection_experts_config(
        template: "SparseTopKMixtureOfExpertsConfig",
    ) -> "SparseTopKMixtureOfExpertsConfig":
        from emperor.experts import RoutingInitializationMode

        return replace(
            template,
            routing_initialization_mode=RoutingInitializationMode.DISABLED,
            sampler_config=None,
            weighted_parameters_flag=False,
            compute_expert_mixture_flag=False,
        )

    @staticmethod
    def reduction_experts_config(
        template: "SparseTopKMixtureOfExpertsConfig",
    ) -> "SparseTopKMixtureOfExpertsConfig":
        from emperor.experts import (
            ExpertWeightingPositionOptions,
            RoutingInitializationMode,
        )

        return replace(
            template,
            routing_initialization_mode=RoutingInitializationMode.DISABLED,
            sampler_config=None,
            weighted_parameters_flag=True,
            compute_expert_mixture_flag=True,
            weighting_position_option=ExpertWeightingPositionOptions.AFTER_EXPERTS,
        )

    def _registry_owner(self) -> type:
        from emperor.attention._variants.mixture.layer import SparseTopKAttention

        return SparseTopKAttention


@dataclass
class SoftMixtureAttentionConfig(MixtureAttentionConfig):
    experts_config: "SoftMixtureOfExpertsConfig | None" = optional_field(
        "Learned query slots and token combination weights with shared keys and values."
    )

    @property
    def expert_branch_count(self) -> int:
        experts = self.experts_config
        self.VALIDATOR.validate_expert_config(experts, "Soft")
        return cast(int, cast("SoftMixtureOfExpertsConfig", experts).num_experts)

    def _registry_owner(self) -> type:
        from emperor.attention._variants.mixture.layer import SoftMixtureAttention

        return SoftMixtureAttention
