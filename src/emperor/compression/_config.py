from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Self, TypeVar, cast

from emperor.compression._methods import (
    CompressionMethodConfig,
    CrossAttentionDecoderConfig,
    DecoderConfig,
    DynamicChunkConfig,
    LatentResamplerConfig,
    LocalGroupConfig,
    LocalPoolConfig,
    LocalProjectionConfig,
    OptimalTransportConfig,
    PatchLayoutConfig,
    SoftClusterConfig,
    SpectralConfig,
    SuperTokenConfig,
    TokenFuserDecoderConfig,
    TokenMergeConfig,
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
    from emperor.attention import MultiHeadAttentionConfig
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
    scorer_config: ConfigBase | None = optional_field(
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
        "Nested settings also select the method when option is omitted."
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
    def selected_option(self) -> CompressionOptions:
        """Resolve the current settings without copying an inferred choice into the template."""
        self.VALIDATOR.validate_option(self.option)
        if self.option is not None:
            return self.option
        settings = self.method_config
        if (
            isinstance(settings, CompressionMethodConfig)
            and settings.OPTION is not None
        ):
            return settings.OPTION
        return CompressionOptions.SOFT_SLOT

    @property
    def settings(self) -> CompressionMethodConfig | None:
        """Read method fields directly on a concrete config or from a nested template."""
        return self if isinstance(self, CompressionMethodConfig) else self.method_config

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
            or self.selected_option is CompressionOptions.DYNAMIC_CHUNK
        ):
            return None
        settings = self.settings
        if isinstance(settings, LocalGroupConfig):
            size = settings.group_size
            if size is not None:
                self.VALIDATOR.validate_local_size(size, length, self.max_slots)
                return (length + size - 1) // size
        return min(length, self.max_slots)

    @property
    def uses_scorer_template(self) -> bool:
        return self.selected_option.uses_scorer and (
            getattr(self.method_config, "scorer_config", None) is None
        )

    @property
    def resolved_scorer(self) -> ConfigBase | None:
        settings = self.method_config
        if (
            isinstance(settings, (SoftClusterConfig, OptimalTransportConfig))
            and settings.scorer_config is not None
        ):
            return settings.scorer_config
        return self.scorer_config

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
        configured = self.settings
        return cast(_Settings, configured) if configured is not None else settings()

    @staticmethod
    def bind_attention(
        config: LatentResamplerConfig | CrossAttentionDecoderConfig,
        input_dim: int,
        max_slots: int,
    ) -> MultiHeadAttentionConfig | None:
        """Bind the latent side of a custom read or write, preserving default attention."""
        template = config.attention_config
        if template is None:
            return None
        read = isinstance(config, LatentResamplerConfig)
        target = template.target_sequence_length
        source = template.source_sequence_length
        return replace(
            template,
            embedding_dim=input_dim,
            num_heads=config.num_heads or template.num_heads or 1,
            target_sequence_length=max_slots if read and target is None else target,
            source_sequence_length=max_slots if not read and source is None else source,
        )

    def resolved_decoder(self) -> DecoderConfig | None:
        decoder = self.decoder_config
        if decoder is None:
            if self.decoder_option is DecoderOptions.TOKEN_FUSER:
                decoder = TokenFuserDecoderConfig()
            elif self.decoder_option is DecoderOptions.CROSS_ATTENTION:
                decoder = CrossAttentionDecoderConfig()
            elif (
                self.selected_option is CompressionOptions.LATENT_RESAMPLER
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
            self.selected_option
            in (CompressionOptions.TOKEN_MIXER, CompressionOptions.SUPER_TOKEN)
            or self.patch_layout is not None
            or self.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
        )

    def _registry_owner(self) -> type[Compression]:
        config_type = _CONFIG_TYPES[self.selected_option]
        return cast("type[Compression]", config_type().registry_owner())

    def build(self, overrides: ConfigBase | None = None) -> Compression:
        selection = self
        if isinstance(overrides, CompressionConfig) and not isinstance(
            self, CompressionMethodConfig
        ):
            if overrides.option is not None or (
                self.option is None and overrides.method_config is not None
            ):
                selection = overrides
        return selection.registry_owner()(self, overrides)

    def update(self, other: ConfigBase) -> Self:
        self.VALIDATOR.validate_overrides(self, other)
        super().update(other)
        return self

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


@dataclass(kw_only=True)
class _ConcreteCompressionConfig(CompressionConfig, CompressionMethodConfig):
    """The concrete class fixes the pair. Only its inputs belong in a saved config."""

    option: CompressionOptions | None = field(default=None, init=False, repr=False)
    method_config: CompressionMethodConfig | None = field(
        default=None, init=False, repr=False
    )
    patch_layout: PatchLayoutConfig | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.option = self.OPTION
        super().__post_init__()

    def __setattr__(self, name: str, value: object) -> None:
        setting = self.__dataclass_fields__.get(name)
        if setting is not None and not setting.init:
            self.VALIDATOR.validate_assignment(self, name, value)
        super().__setattr__(name, value)


@dataclass(kw_only=True)
class _SlotCompressionConfig(_ConcreteCompressionConfig):
    # The method fields take precedence for assignment and local projection configs.
    scorer_config: ConfigBase | None = field(default=None, init=False, repr=False)
    compression_model_config: ConfigBase | None = field(
        default=None, init=False, repr=False
    )
    decompression_model_config: ConfigBase | None = field(
        default=None, init=False, repr=False
    )


@dataclass(kw_only=True)
class _PatchCompressionConfig(_SlotCompressionConfig):
    patch_layout: PatchLayoutConfig | None = optional_field(
        "Original patch grid and leading special positions supplied by the image model."
    )


@dataclass(kw_only=True)
class SoftSlotCompressionConfig(_ConcreteCompressionConfig):
    OPTION = CompressionOptions.SOFT_SLOT

    compression_model_config: ConfigBase | None = field(
        default=None, init=False, repr=False
    )
    decompression_model_config: ConfigBase | None = field(
        default=None, init=False, repr=False
    )

    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.soft_slot import SoftSlotCompression

        return SoftSlotCompression


@dataclass(kw_only=True)
class TokenMixerCompressionConfig(_ConcreteCompressionConfig):
    OPTION = CompressionOptions.TOKEN_MIXER

    scorer_config: ConfigBase | None = field(default=None, init=False, repr=False)

    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.token_mixer import TokenMixerCompression

        return TokenMixerCompression


@dataclass(kw_only=True)
class SoftClusterCompressionConfig(SoftClusterConfig, _SlotCompressionConfig):
    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.soft_cluster import SoftClusterCompression

        return SoftClusterCompression


@dataclass(kw_only=True)
class LocalPoolCompressionConfig(LocalPoolConfig, _SlotCompressionConfig):
    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.local_pool import LocalPoolCompression

        return LocalPoolCompression


@dataclass(kw_only=True)
class LocalProjectionCompressionConfig(LocalProjectionConfig, _SlotCompressionConfig):
    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.local_projection import (
            LocalProjectionCompression,
        )

        return LocalProjectionCompression


@dataclass(kw_only=True)
class SuperTokenCompressionConfig(SuperTokenConfig, _PatchCompressionConfig):
    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.super_token import SuperTokenCompression

        return SuperTokenCompression


@dataclass(kw_only=True)
class LatentResamplerCompressionConfig(LatentResamplerConfig, _SlotCompressionConfig):
    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.latent_resampler import (
            LatentResamplerCompression,
        )

        return LatentResamplerCompression


@dataclass(kw_only=True)
class TokenMergeCompressionConfig(TokenMergeConfig, _PatchCompressionConfig):
    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.token_merge import TokenMergeCompression

        return TokenMergeCompression


@dataclass(kw_only=True)
class SpectralCompressionConfig(SpectralConfig, _PatchCompressionConfig):
    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.spectral import SpectralCompression

        return SpectralCompression


@dataclass(kw_only=True)
class OptimalTransportCompressionConfig(OptimalTransportConfig, _SlotCompressionConfig):
    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.optimal_transport import (
            OptimalTransportCompression,
        )

        return OptimalTransportCompression


@dataclass(kw_only=True)
class DynamicChunkCompressionConfig(DynamicChunkConfig, _SlotCompressionConfig):
    def _registry_owner(self) -> type[Compression]:
        from emperor.compression._variants.dynamic_chunk import DynamicChunkCompression

        return DynamicChunkCompression


# Enum-based templates and CLI flags use the same owners as concrete configs.
_CONFIG_TYPES = {
    config.OPTION: config
    for config in (
        SoftSlotCompressionConfig,
        TokenMixerCompressionConfig,
        SoftClusterCompressionConfig,
        LocalPoolCompressionConfig,
        LocalProjectionCompressionConfig,
        SuperTokenCompressionConfig,
        LatentResamplerCompressionConfig,
        TokenMergeCompressionConfig,
        SpectralCompressionConfig,
        OptimalTransportCompressionConfig,
        DynamicChunkCompressionConfig,
    )
}
