"""Construction settings for stack-based and gated feed-forward modules."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from emperor.config import ConfigBase, optional_field
from emperor.layers import LayerStackConfig, RecurrentCompositionConfig

if TYPE_CHECKING:
    from emperor.experts import MixtureOfExpertsModelConfig


@dataclass
class SwiGLUFeedForwardConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature width.")
    output_dim: int | None = optional_field("Output feature width.")
    hidden_dim: int | None = optional_field(
        "Width of the two gated intermediate branches."
    )

    def _registry_owner(self) -> type:
        from emperor.transformer._feed_forward.variants.swiglu import SwiGLUFeedForward

        return SwiGLUFeedForward


@dataclass
class FeedForwardConfig(ConfigBase):
    input_dim: int | None = optional_field("Feed-forward input feature dimension.")
    output_dim: int | None = optional_field("Feed-forward output feature dimension.")
    stack_config: "LayerStackConfig | MixtureOfExpertsModelConfig | RecurrentCompositionConfig | None" = optional_field(  # noqa: E501
        "Either a LayerStackConfig (plain feed-forward stack), a "
        "MixtureOfExpertsModelConfig (mixture-of-experts model that manages its "
        "own routing state), or a concrete recurrent composition wrapping either "
        "form. "
        "Depth lives on the inner config."
    )

    def _registry_owner(self) -> type:
        from emperor.transformer._feed_forward.variants.standard import FeedForward

        return FeedForward
