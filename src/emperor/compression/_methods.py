"""Typed settings owned by the selected compression method or output decoder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, cast

from emperor.compression._options import (
    CompressionAxisOptions,
    CompressionOptions,
    DecoderOptions,
    DecoderQueryOptions,
    LocalPoolOptions,
)
from emperor.config import ConfigBase, optional_field

if TYPE_CHECKING:
    from emperor.attention import MultiHeadAttentionConfig
    from emperor.compression._config import CompressionConfig


@dataclass(kw_only=True)
class PatchLayoutConfig(ConfigBase):
    rows: int | None = optional_field("Patch grid height, excluding special tokens.")
    columns: int | None = optional_field("Patch grid width, excluding special tokens.")
    prefix_tokens: int | None = optional_field(
        "Number of leading special positions kept inside the slot budget. Default 0."
    )

    @property
    def length(self) -> int:
        return cast(int, self.rows) * cast(int, self.columns) + (
            self.prefix_tokens or 0
        )


@dataclass(kw_only=True)
class DecoderConfig(ConfigBase):
    input_dim: int | None = optional_field("Feature width supplied by the compressor.")
    max_slots: int | None = optional_field("Slot capacity supplied by the compressor.")


@dataclass(kw_only=True)
class CrossAttentionDecoderConfig(DecoderConfig):
    OPTION = DecoderOptions.CROSS_ATTENTION

    num_heads: int | None = optional_field("Output attention heads. Defaults to one.")
    attention_config: MultiHeadAttentionConfig | None = optional_field(
        "Independent projected attention reading the processed slots."
    )
    query_option: DecoderQueryOptions | None = optional_field(
        "Original INPUT vectors (default), POSITIONAL encoding or LEARNED queries."
    )
    max_positions: int | None = optional_field(
        "Capacity of the LEARNED query table in original positions."
    )

    def _registry_owner(self) -> type:
        from emperor.compression._cross_attention import CrossAttentionDecoder

        return CrossAttentionDecoder


@dataclass(kw_only=True)
class TokenFuserDecoderConfig(DecoderConfig):
    OPTION = DecoderOptions.TOKEN_FUSER

    scorer_config: ConfigBase | None = optional_field(
        "Independent model from each original token to sigmoid slot gates."
    )
    mix_slots_flag: bool | None = optional_field(
        "Learn a shared linear transformation across processed slots before fusion."
    )

    def _registry_owner(self) -> type:
        from emperor.compression._token_fuser import TokenFuserDecoder

        return TokenFuserDecoder


@dataclass(kw_only=True)
class CompressionMethodConfig(ConfigBase):
    """Fields shared by a concrete compressor and its nested settings form."""

    OPTION: ClassVar[CompressionOptions | None] = None


@dataclass(kw_only=True)
class SoftClusterConfig(CompressionMethodConfig):
    OPTION = CompressionOptions.SOFT_CLUSTER

    temperature: float | None = optional_field(
        "Positive temperature for competition across slots. Default 1."
    )
    scorer_config: ConfigBase | None = optional_field(
        "Optional custom row model producing assignment logits for each token."
    )


@dataclass(kw_only=True)
class OptimalTransportConfig(CompressionMethodConfig):
    OPTION = CompressionOptions.OPTIMAL_TRANSPORT

    temperature: float | None = optional_field(
        "Positive entropic regularization for the transport plan. Default 1."
    )
    iterations: int | None = optional_field(
        "Maximum number of alternating row and column normalizations. Default 32."
    )
    tolerance: float | None = optional_field(
        "Absolute marginal error for early stopping. Zero (default) runs all iterations."
    )
    scorer_config: ConfigBase | None = optional_field(
        "Optional custom row model producing affinities to the slots."
    )


@dataclass(kw_only=True)
class LocalGroupConfig(CompressionMethodConfig):
    group_size: int | None = optional_field(
        "Exact contiguous group width. The final group can be shorter. Leave blank "
        "to balance the valid positions across the available slots."
    )

    def capacity(self, config: CompressionConfig) -> int:
        if self.group_size is not None:
            return self.group_size
        length = (
            config.input_dim
            if config.axis is CompressionAxisOptions.FEATURE
            else config.sequence_length
        )
        if length is None:
            return 4
        slots = config.slot_budget
        return (length + slots - 1) // slots


@dataclass(kw_only=True)
class LocalPoolConfig(LocalGroupConfig):
    OPTION = CompressionOptions.LOCAL_POOL

    pooling: LocalPoolOptions | None = optional_field(
        "Reduction over neighboring positions. MEAN (default), MAX, or LEARNED."
    )
    interpolation_flag: bool | None = optional_field(
        "Interpolate between group centers instead of repeating each slot."
    )


@dataclass(kw_only=True)
class LocalProjectionConfig(LocalGroupConfig):
    OPTION = CompressionOptions.LOCAL_PROJECTION

    compression_model_config: ConfigBase | None = optional_field(
        "Model projecting packed group features to one slot vector."
    )
    decompression_model_config: ConfigBase | None = optional_field(
        "Independent model expanding a processed slot to its original group."
    )


@dataclass(kw_only=True)
class SuperTokenConfig(CompressionMethodConfig):
    OPTION = CompressionOptions.SUPER_TOKEN

    neighbors: int | None = optional_field(
        "Local center candidates per patch. Default 9."
    )
    refinement_iterations: int | None = optional_field(
        "Positive number of association and center updates. Default one."
    )
    temperature: float | None = optional_field("Positive association temperature.")
    similarity_model_config: ConfigBase | None = optional_field(
        "Optional feature transform for patch to spatial center similarity."
    )


@dataclass(kw_only=True)
class LatentResamplerConfig(CompressionMethodConfig):
    OPTION = CompressionOptions.LATENT_RESAMPLER

    num_heads: int | None = optional_field(
        "Latent read attention heads. Defaults to one."
    )
    attention_config: MultiHeadAttentionConfig | None = optional_field(
        "Custom attention to read input positions into latent queries."
    )
    read_iterations: int | None = optional_field(
        "Number of read refinements sharing one attention model. Default one."
    )
    output_config: CrossAttentionDecoderConfig | None = optional_field(
        "Native cross-attention write settings, independent from the reader."
    )


@dataclass(kw_only=True)
class TokenMergeConfig(CompressionMethodConfig):
    OPTION = CompressionOptions.TOKEN_MERGE

    similarity_model_config: ConfigBase | None = optional_field(
        "Optional learned transform for matching and weighting merged tokens."
    )
    temperature: float | None = optional_field(
        "Positive temperature for learned merging."
    )


@dataclass(kw_only=True)
class SpectralConfig(CompressionMethodConfig):
    """Orthonormal DCT-II in sequence order, retaining the lowest frequencies."""

    OPTION = CompressionOptions.SPECTRAL


@dataclass(kw_only=True)
class DynamicChunkConfig(CompressionMethodConfig):
    OPTION = CompressionOptions.DYNAMIC_CHUNK

    boundary_model_config: ConfigBase | None = optional_field(
        "Row model producing a boundary logit per position. Defaults to a biased linear."
    )
    threshold: float | None = optional_field(
        "Probability threshold for starting a new group. Default 0.5."
    )
    temperature: float | None = optional_field(
        "Positive boundary sigmoid temperature. Default 1."
    )
