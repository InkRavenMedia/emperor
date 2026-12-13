"""Configuration for independent token and slot mixtures."""

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

from emperor.config import ConfigBase, optional_field
from emperor.experts._options import (
    DroppedTokenOptions,
    ExpertWeightingPositionOptions,
    RoutingInitializationMode,
)
from emperor.layers import LayerConfig

if TYPE_CHECKING:
    from emperor.experts._routing.soft import SoftMoERouter
    from emperor.experts._variants.soft import SoftExperts
    from emperor.layers import LayerStackConfig, RecurrentCompositionConfig
    from emperor.sampler import RouterConfig, SamplerConfig


@dataclass
class MixtureOfExpertsConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature dimension for each expert.")
    output_dim: int | None = optional_field("Output feature dimension for each expert.")
    num_experts: int | None = optional_field("Number of independent expert networks.")
    expert_model_config: "LayerStackConfig | RecurrentCompositionConfig | None" = (
        optional_field("Model template built independently for each expert.")
    )

    def _registry_owner(self) -> type:
        raise ValueError(
            "MixtureOfExpertsConfig is abstract. Choose a concrete mixture config."
        )


@dataclass
class TokenMixtureOfExpertsConfig(MixtureOfExpertsConfig):
    sampler_config: "SamplerConfig | None" = optional_field(
        "Router and sampler template for layer-owned or shared token selection."
    )
    routing_initialization_mode: RoutingInitializationMode | None = optional_field(
        "LAYER builds one sampler per layer. SHARED samples once for the stack. "
        "DISABLED consumes assignments supplied by the caller."
    )
    weighted_parameters_flag: bool | None = optional_field(
        "Whether to weight expert contributions by routing probabilities."
    )
    weighting_position_option: ExpertWeightingPositionOptions | None = optional_field(
        "Apply routing probabilities to the expert inputs or to the expert outputs."
    )
    compute_expert_mixture_flag: bool | None = optional_field(
        "Sum expert contributions per token. False returns one row per assignment."
    )

    @property
    def routing_width(self) -> int | None:
        """Number of assignments per token, once the template has been resolved."""
        raise NotImplementedError("A token mixture must define its routing width.")

    def resolve_sampler_config(self) -> "SamplerConfig":
        """Supply a missing sampler width without mutating a reusable template."""
        sampler = cast("SamplerConfig", self.sampler_config)
        if sampler.top_k is None:
            return replace(sampler, top_k=self.routing_width)
        return sampler

    def _registry_owner(self) -> type:
        raise ValueError(
            "TokenMixtureOfExpertsConfig is abstract. Choose a concrete token mixture config."
        )


@dataclass
class DenseMixtureOfExpertsConfig(TokenMixtureOfExpertsConfig):
    """Send every token to every expert."""

    @property
    def routing_width(self) -> int | None:
        return self.num_experts

    def _registry_owner(self) -> type:
        from ._variants.dense import DenseMixtureOfExperts

        return DenseMixtureOfExperts


@dataclass
class SparseTopKMixtureOfExpertsConfig(TokenMixtureOfExpertsConfig):
    top_k: int | None = optional_field(
        "Number of experts per token, from one to num_experts minus one."
    )
    capacity_factor: float | None = optional_field(
        "Multiplier on the mean assignments per expert. Zero disables the limit."
    )
    dropped_token_behavior: DroppedTokenOptions | None = optional_field(
        "Return zeros (ZEROS, default) or the input (IDENTITY) for dropped assignments."
    )

    @property
    def routing_width(self) -> int | None:
        return self.top_k

    def _registry_owner(self) -> type:
        from ._variants.sparse_top_k import SparseTopKMixtureOfExperts

        return SparseTopKMixtureOfExperts


@dataclass
class SoftMoERouterConfig(ConfigBase):
    input_dim: int | None = optional_field("Routing feature dimension.")
    num_experts: int | None = optional_field("Number of experts receiving slots.")
    slots_per_expert: int | None = optional_field(
        "Positive number of slots assigned to each expert."
    )
    router_config: "RouterConfig | None" = optional_field(
        "Scoring network producing num_experts * slots_per_expert raw logits."
    )

    def _registry_owner(self) -> type["SoftMoERouter"]:
        from ._routing.soft import SoftMoERouter

        return SoftMoERouter


@dataclass
class SoftMixtureOfExpertsConfig(MixtureOfExpertsConfig):
    """Pool tokens into slots and reconstruct each sequence from expert outputs."""

    slots_per_expert: int | None = optional_field(
        "Positive number of slots each expert processes per sequence or causal prefix."
    )
    router_config: "RouterConfig | None" = optional_field(
        "Noiseless scorer. Its stack retains its own width and depth and uses "
        "the expert's linear layer template with independent parameters."
    )

    def _registry_owner(self) -> type:
        from ._variants.soft import SoftMixtureOfExperts

        return SoftMixtureOfExperts

    def build_experts(self) -> "SoftExperts":
        """Build a slot bank for projections that share routing across operations."""
        from ._variants.soft import SoftExperts

        return SoftExperts(self)

    def resolve_router_config(self) -> SoftMoERouterConfig:
        """Bind the expert layer template without modifying either caller-owned stack."""
        slot_router = SoftMoERouterConfig(
            input_dim=self.input_dim,
            num_experts=self.num_experts,
            slots_per_expert=self.slots_per_expert,
            router_config=self.router_config,
        )
        router_owner = cast("type[SoftMoERouter]", slot_router.registry_owner())
        validator = router_owner.VALIDATOR
        validator.validate_scoring_template(slot_router)
        validator.validate_expert_stack(self.expert_model_config)
        router = cast("RouterConfig", slot_router.router_config)
        scoring_stack = cast("LayerStackConfig", router.model_config)
        expert_stack = cast("LayerStackConfig", self.expert_model_config)
        expert_layer = cast(LayerConfig, expert_stack.layer_config)
        scoring_layer = replace(
            cast(LayerConfig, scoring_stack.layer_config),
            layer_model_config=deepcopy(expert_layer.layer_model_config),
        )
        scoring_stack = replace(scoring_stack, layer_config=scoring_layer)
        slot_router.router_config = replace(router, model_config=scoring_stack)
        return slot_router


@dataclass
class MixtureOfExpertsLayerConfig(LayerConfig):
    def _registry_owner(self) -> type:
        from ._layers.layer import MixtureOfExpertsLayer

        return MixtureOfExpertsLayer


@dataclass
class MixtureOfExpertsModelConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature dimension for the stack.")
    output_dim: int | None = optional_field("Output feature dimension for the stack.")
    stack_config: "LayerStackConfig | None" = optional_field(
        "Stack of expert layers. The layer's mixture config owns routing choices."
    )

    def _registry_owner(self) -> type:
        from ._model import MixtureOfExpertsModel

        return MixtureOfExpertsModel
