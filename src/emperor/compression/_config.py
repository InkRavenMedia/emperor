from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self, TypeVar, cast

from emperor.compression._methods import (
    CompressionMethodConfig,
    CrossAttentionDecoderConfig,
    DecoderConfig,
    LatentResamplerConfig,
    LocalGroupConfig,
    PatchLayoutConfig,
    TokenFuserDecoderConfig,
)
from emperor.compression._options import (
    CompressionAxisOptions,
    CompressionOptions,
    DecoderOptions,
    RestorationOptions,
)
from emperor.compression._validation import CompressionValidator
from emperor.config import ConfigBase, optional_field
from emperor.linears import LinearLayerConfig

if TYPE_CHECKING:
    from emperor.compression._base import Compression


_Settings = TypeVar("_Settings", bound=CompressionMethodConfig)


@dataclass(kw_only=True)
class CompressionConfig(ConfigBase):
    VALIDATOR = CompressionValidator

    input_dim: int | None = optional_field(
        "Feature width before compression, supplied by the enclosing model."
    )
    max_slots: int | None = optional_field(
        "Compressed width or token count. A slot budget includes protected positions."
    )
    scorer_config: LinearLayerConfig | None = optional_field(
        "SOFT_SLOT, SOFT_CLUSTER or OPTIMAL_TRANSPORT linear or adaptive scorer. Scores each input token, or each "
        "scalar for FEATURE. Defaults to an inherited template or a biased linear."
    )
    option: CompressionOptions | None = optional_field(
        "Compression method. Defaults to SOFT_SLOT when enabled."
    )
    axis: CompressionAxisOptions | None = optional_field(
        "SEQUENCE shortens the token axis (default). FEATURE shortens the last axis per row."
    )
    sequence_length: int | None = optional_field(
        "Fixed length for TOKEN_MIXER or append, or length hint for local groups or latent queries."
    )
    compression_model_config: ConfigBase | None = optional_field(
        "TOKEN_MIXER model mapping the original axis to max_slots. Defaults to a linear."
    )
    decompression_model_config: ConfigBase | None = optional_field(
        "Independent TOKEN_MIXER model restoring the original axis. Defaults to a linear."
    )
    share_parameters_flag: bool | None = optional_field(
        "Share adaptive parameters across channels within each image for "
        "token-axis projections, including suffix generation. Defaults to False."
    )
    restoration_option: RestorationOptions | None = optional_field(
        "DECOMPRESS restores all positions (default). PRESERVE_AND_APPEND keeps "
        "the processed slots and generates only the remaining latent positions."
    )
    generator_model_config: ConfigBase | None = optional_field(
        "Token-axis generator from max_slots to sequence_length minus max_slots. "
        "Used only with PRESERVE_AND_APPEND."
    )
    generator_gate_flag: bool | None = optional_field(
        "Scale only appended vectors by a learned scalar initialized to 0.01. "
        "Disabled by default."
    )

    method_config: CompressionMethodConfig | None = optional_field(
        "Optional typed settings for the selected method. The method owns its defaults."
    )
    decoder_option: DecoderOptions | None = optional_field(
        "Override native sequence recovery with CROSS_ATTENTION or TOKEN_FUSER."
    )
    decoder_config: DecoderConfig | None = optional_field(
        "Custom independent decoder. Its concrete type also selects the decoder."
    )
    patch_layout: PatchLayoutConfig | None = optional_field(
        "Original patch grid and leading special positions for spatial or ordered methods."
    )

    @property
    def feature_width(self) -> int:
        return (
            1
            if self.axis is CompressionAxisOptions.FEATURE
            else cast(int, self.input_dim)
        )

    @property
    def prefix_tokens(self) -> int:
        return (self.patch_layout.prefix_tokens or 0) if self.patch_layout else 0

    @property
    def slot_budget(self) -> int:
        return cast(int, self.max_slots) - self.prefix_tokens

    def compressed_length(self, length: int | None) -> int | None:
        """Return the physical slot count when the input length determines it."""
        if (
            length is None
            or self.max_slots is None
            or self.option is CompressionOptions.DYNAMIC_CHUNK
        ):
            return None
        if isinstance(self.method_config, LocalGroupConfig):
            size = self.method_config.group_size
            if size is not None:
                self.VALIDATOR.validate_local_size(size, length, self.max_slots)
                return (length + size - 1) // size
        return min(length, self.max_slots)

    @property
    def uses_scorer_template(self) -> bool:
        return (self.option or CompressionOptions.SOFT_SLOT).uses_scorer and (
            getattr(self.method_config, "scorer_config", None) is None
        )

    @property
    def use_native_decoder(self) -> bool:
        return (
            self.restoration_option is not RestorationOptions.PRESERVE_AND_APPEND
            and self.decoder_config is None
            and self.decoder_option is None
        )

    @property
    def selected_decoder(self) -> DecoderOptions | None:
        if isinstance(
            self.decoder_config, (TokenFuserDecoderConfig, CrossAttentionDecoderConfig)
        ):
            return self.decoder_config.OPTION
        return self.decoder_option

    def method_or_default(self, settings: type[_Settings]) -> _Settings:
        return (
            cast(_Settings, self.method_config)
            if self.method_config is not None
            else settings()
        )

    def resolved_decoder(self) -> DecoderConfig | None:
        decoder = self.decoder_config
        if decoder is None:
            if self.decoder_option is DecoderOptions.TOKEN_FUSER:
                decoder = TokenFuserDecoderConfig()
            elif self.decoder_option is DecoderOptions.CROSS_ATTENTION:
                decoder = CrossAttentionDecoderConfig()
            elif (
                self.option is CompressionOptions.LATENT_RESAMPLER
                and self.use_native_decoder
            ):
                decoder = (
                    self.method_or_default(LatentResamplerConfig).output_config
                    or CrossAttentionDecoderConfig()
                )
        if decoder is None:
            return None
        return replace(decoder, input_dim=self.input_dim, max_slots=self.max_slots)

    @property
    def requires_fixed_sequence(self) -> bool:
        return self.axis is not CompressionAxisOptions.FEATURE and (
            self.option
            in (CompressionOptions.TOKEN_MIXER, CompressionOptions.SUPER_TOKEN)
            or self.patch_layout is not None
            or self.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
        )

    def _registry_owner(self) -> type[Compression]:
        if self.option is None or self.option is CompressionOptions.SOFT_SLOT:
            from emperor.compression._variants.soft_slot import SoftSlotCompression

            return SoftSlotCompression
        if self.option is CompressionOptions.SOFT_CLUSTER:
            from emperor.compression._variants.soft_cluster import (
                SoftClusterCompression,
            )

            return SoftClusterCompression
        if self.option is CompressionOptions.LOCAL_POOL:
            from emperor.compression._variants.local_pool import LocalPoolCompression

            return LocalPoolCompression
        if self.option is CompressionOptions.LOCAL_PROJECTION:
            from emperor.compression._variants.local_projection import (
                LocalProjectionCompression,
            )

            return LocalProjectionCompression
        if self.option is CompressionOptions.SUPER_TOKEN:
            from emperor.compression._variants.super_token import SuperTokenCompression

            return SuperTokenCompression
        if self.option is CompressionOptions.LATENT_RESAMPLER:
            from emperor.compression._variants.latent_resampler import (
                LatentResamplerCompression,
            )

            return LatentResamplerCompression
        if self.option is CompressionOptions.TOKEN_MERGE:
            from emperor.compression._variants.token_merge import TokenMergeCompression

            return TokenMergeCompression
        if self.option is CompressionOptions.SPECTRAL:
            from emperor.compression._variants.spectral import SpectralCompression

            return SpectralCompression
        if self.option is CompressionOptions.OPTIMAL_TRANSPORT:
            from emperor.compression._variants.optimal_transport import (
                OptimalTransportCompression,
            )

            return OptimalTransportCompression
        if self.option is CompressionOptions.DYNAMIC_CHUNK:
            from emperor.compression._variants.dynamic_chunk import (
                DynamicChunkCompression,
            )

            return DynamicChunkCompression
        self.VALIDATOR.validate_token_mixer_option(self.option)
        from emperor.compression._variants.token_mixer import TokenMixerCompression

        return TokenMixerCompression

    def build(self, overrides: ConfigBase | None = None) -> Compression:
        self.VALIDATOR.validate_overrides(overrides)
        overrides = cast(CompressionConfig | None, overrides)
        selection = self
        if overrides is not None and overrides.option is not None:
            selection = replace(self, option=overrides.option)
        return selection.registry_owner()(self, overrides)

    def with_scorer_template(
        self, template: LinearLayerConfig | None, input_dim: int | None
    ) -> Self:
        if (
            not self.uses_scorer_template
            or self.scorer_config is not None
            or template is None
        ):
            return self
        scorer = replace(
            deepcopy(template),
            input_dim=1 if self.axis is CompressionAxisOptions.FEATURE else input_dim,
            output_dim=self.max_slots,
            bias_flag=True if template.bias_flag is None else template.bias_flag,
        )
        return replace(self, scorer_config=scorer)
