from __future__ import annotations

import math
from dataclasses import fields
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import AdaptiveGroupingTraversal, ConfigurationVisit
from emperor.compression._methods import (
    CompressionMethodConfig,
    CrossAttentionDecoderConfig,
    DecoderConfig,
    LatentResamplerConfig,
    LocalProjectionConfig,
    OptimalTransportConfig,
    PatchLayoutConfig,
    SoftClusterConfig,
    TokenFuserDecoderConfig,
)
from emperor.compression._options import (
    CompressionAxisOptions,
    CompressionOptions,
    DecoderOptions,
    RestorationOptions,
)
from emperor.config import ConfigBase
from emperor.linears import LinearLayerConfig

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.compression._base import Compression
    from emperor.compression._config import CompressionConfig
    from emperor.layers import LayerState


class CompressionValidator:
    @classmethod
    def validate(
        cls,
        config: CompressionConfig,
        *,
        physical_length: int | None = None,
        implementation: type[Compression] | None = None,
    ) -> None:
        if type(config.input_dim) is not int or config.input_dim <= 0:
            raise ValueError("Compression input_dim must be a positive feature width.")
        if type(config.max_slots) is not int or config.max_slots <= 0:
            raise ValueError("Compression max_slots must be a positive integer.")
        if config.axis is not None and not isinstance(
            cast(object, config.axis), CompressionAxisOptions
        ):
            raise TypeError("Compression axis must be a CompressionAxisOptions member.")
        if (
            config.share_parameters_flag is not None
            and type(config.share_parameters_flag) is not bool
        ):
            raise TypeError("Compression share_parameters_flag must be a bool.")

        cls.validate_restoration(config)
        cls.validate_selection(config)
        cls.validate_layout(config)
        if config.axis is CompressionAxisOptions.FEATURE:
            if config.max_slots > config.input_dim:
                raise ValueError("FEATURE max_slots cannot exceed input_dim.")
            if config.sequence_length is not None or config.share_parameters_flag:
                raise ValueError(
                    "FEATURE does not use sequence_length or channel sharing."
                )
        if (
            config.requires_fixed_sequence
            and config.patch_layout is None
            and (
                type(config.sequence_length) is not int
                or config.sequence_length < config.max_slots
            )
        ):
            raise ValueError(
                "TOKEN_MIXER and PRESERVE_AND_APPEND require an integer sequence_length >= max_slots."
            )
        owner = cast("type[Compression]", config.registry_owner())
        if implementation is not None and not issubclass(implementation, owner):
            raise TypeError(
                f"{implementation.__name__} cannot build the configured {owner.__name__} method."
            )
        owner.VALIDATOR.validate_method(config)
        length = physical_length
        if length is None:
            length = (
                config.patch_layout.length
                if config.patch_layout
                else config.sequence_length
            )
        settings = config.settings
        if length is not None and isinstance(settings, LatentResamplerConfig):
            attention = settings.attention_config
            if (
                attention is not None
                and attention.source_sequence_length is not None
                and attention.source_sequence_length < length
            ):
                raise ValueError(
                    "source_sequence_length cannot hold all latent reader inputs."
                )
        decoder = config.resolved_decoder()
        if isinstance(decoder, CrossAttentionDecoderConfig):
            from emperor.compression._cross_attention import CrossAttentionDecoder

            CrossAttentionDecoder.VALIDATOR.validate(decoder)
            if length is not None:
                CrossAttentionDecoder.VALIDATOR.validate_length(
                    decoder, length, config.compressed_length(length)
                )
        elif isinstance(decoder, TokenFuserDecoderConfig):
            from emperor.compression._token_fuser import TokenFuserDecoder

            TokenFuserDecoder.VALIDATOR.validate(decoder)

    @classmethod
    def validate_selection(cls, config: CompressionConfig) -> None:
        option = config.selected_option
        if (
            config.axis is CompressionAxisOptions.FEATURE
            and not option.supports_features
        ):
            raise ValueError(f"{option.name} requires SEQUENCE compression.")
        settings = cast("type[Compression]", config.registry_owner()).METHOD_CONFIG
        if config.method_config is not None and (
            settings is None or type(config.method_config) is not settings
        ):
            raise TypeError(f"method_config is incompatible with {option.name}.")
        cls.validate_decoder(config)
        if (
            config.scorer_config is not None
            and not isinstance(config.scorer_config, LinearLayerConfig)
            and not isinstance(config, (SoftClusterConfig, OptimalTransportConfig))
        ):
            raise TypeError(
                "Compression scorer_config must be a linear or adaptive linear config."
            )
        if option in (CompressionOptions.TOKEN_MIXER, CompressionOptions.SOFT_SLOT):
            cls.__validate_legacy_method(config)
            return
        if config.scorer_config is not None:
            if not option.uses_scorer:
                raise ValueError(f"{option.name} does not use scorer_config.")
            if not config.uses_scorer_template:
                raise ValueError(
                    "Supply the scorer only once, either on compression or method_config."
                )
        if not isinstance(config, LocalProjectionConfig) and (
            config.compression_model_config is not None
            or config.decompression_model_config is not None
        ):
            raise ValueError(f"Use {option.name} method_config for custom projections.")
        if (
            config.share_parameters_flag
            and config.restoration_option is not RestorationOptions.PRESERVE_AND_APPEND
        ):
            raise ValueError(
                "Channel sharing requires TOKEN_MIXER or PRESERVE_AND_APPEND."
            )
        if (
            option is CompressionOptions.DYNAMIC_CHUNK
            and config.restoration_option is RestorationOptions.PRESERVE_AND_APPEND
        ):
            raise ValueError(
                "DYNAMIC_CHUNK has variable slot counts and cannot append a fixed suffix."
            )

    @staticmethod
    def validate_layout(config: CompressionConfig) -> None:
        option = config.selected_option
        layout = config.patch_layout
        if layout is None:
            if option is CompressionOptions.SUPER_TOKEN:
                raise ValueError("SUPER_TOKEN requires an original image patch_layout.")
            if (
                config.sequence_length is not None
                and not config.requires_fixed_sequence
            ):
                if option not in (
                    CompressionOptions.LOCAL_POOL,
                    CompressionOptions.LOCAL_PROJECTION,
                    CompressionOptions.LATENT_RESAMPLER,
                ):
                    raise ValueError(f"{option.name} does not use sequence_length.")
                if (
                    type(config.sequence_length) is not int
                    or config.sequence_length < 1
                ):
                    raise ValueError(
                        "Compression sequence_length must be a positive integer."
                    )
            return
        if not isinstance(cast(object, layout), PatchLayoutConfig):
            raise TypeError("patch_layout requires a PatchLayoutConfig.")
        if (
            config.axis is CompressionAxisOptions.FEATURE
            or not option.uses_patch_layout
        ):
            raise ValueError(
                "Only spatial, merge and spectral sequence methods use patch_layout."
            )
        for size in (layout.rows, layout.columns):
            if type(size) is not int or size <= 0:
                raise ValueError(
                    "Patch layout rows and columns must be positive integers."
                )
        if layout.prefix_tokens is not None and (
            type(layout.prefix_tokens) is not int or layout.prefix_tokens < 0
        ):
            raise ValueError("prefix_tokens must be a nonnegative integer.")
        if config.slot_budget < 1:
            raise ValueError(
                "max_slots must leave at least one patch slot after protected prefix tokens."
            )
        if config.sequence_length is not None and (
            type(config.sequence_length) is not int
            or config.sequence_length != layout.length
        ):
            raise ValueError("sequence_length must match the patch layout.")
        if config.restoration_option is RestorationOptions.PRESERVE_AND_APPEND and (
            config.sequence_length is None
            or config.slot_budget > layout.length - config.prefix_tokens
        ):
            raise ValueError(
                "PRESERVE_AND_APPEND requires a fixed sequence_length >= max_slots."
            )

    @classmethod
    def validate_decoder(cls, config: CompressionConfig) -> None:
        if config.decoder_option is not None and not isinstance(
            cast(object, config.decoder_option), DecoderOptions
        ):
            raise TypeError("decoder_option requires a DecoderOptions member.")
        decoder = config.decoder_config
        settings = config.settings
        if (
            isinstance(settings, LatentResamplerConfig)
            and settings.output_config is not None
        ):
            if not config.use_native_decoder:
                raise ValueError(
                    "Latent output_config conflicts with the selected restoration."
                )
            decoder = settings.output_config
            if type(decoder) is not CrossAttentionDecoderConfig:
                raise TypeError("output_config requires a CrossAttentionDecoderConfig.")
        if decoder is not None:
            cls.validate_decoder_template(decoder, config)
        if config.decoder_option is None and decoder is None:
            return
        if config.axis is CompressionAxisOptions.FEATURE:
            raise ValueError("Independent decoders require the SEQUENCE axis.")
        if config.restoration_option is RestorationOptions.PRESERVE_AND_APPEND:
            raise ValueError(
                "Independent decoders cannot be combined with PRESERVE_AND_APPEND."
            )
        if config.decompression_model_config is not None:
            raise ValueError(
                "Independent decoders conflict with decompression_model_config."
            )

    @staticmethod
    def validate_decoder_template(
        decoder: DecoderConfig, config: CompressionConfig
    ) -> None:
        if not isinstance(
            decoder, (CrossAttentionDecoderConfig, TokenFuserDecoderConfig)
        ):
            raise TypeError(
                "decoder_config must be a cross-attention or token fuser configuration."
            )
        if (
            config.decoder_option is not None
            and decoder.OPTION is not config.decoder_option
        ):
            raise ValueError("decoder_option conflicts with decoder_config.")
        for name in ("input_dim", "max_slots"):
            supplied = getattr(decoder, name)
            expected = getattr(config, name)
            if supplied is not None and (
                type(supplied) is not int
                or (expected is not None and supplied != expected)
            ):
                raise ValueError(f"Decoder {name} must match the compression setting.")

    @staticmethod
    def validate_enclosed(compression: CompressionConfig, block: object) -> None:
        if compression.axis is CompressionAxisOptions.FEATURE:
            return
        from emperor.compression._config import CompressionConfig

        for visit in ConfigurationVisit.walk(
            block, "compressed block", stop_at=CompressionConfig
        ):
            if not isinstance(visit.config, CompressionConfig):
                continue
            if visit.config.patch_layout is not None:
                raise ValueError(
                    f"{visit.path} cannot use an original patch grid after sequence compression."
                )
            if (
                compression.selected_option is CompressionOptions.DYNAMIC_CHUNK
                and visit.config.requires_fixed_sequence
            ):
                raise ValueError(
                    f"DYNAMIC_CHUNK cannot enclose fixed sequence compression at {visit.path}."
                )

    @staticmethod
    def validate_local_size(size: int, length: int | None, slots: int) -> None:
        if type(size) is not int or size < 1:
            raise ValueError("group_size must be a positive integer.")
        if length is not None and length > slots * size:
            raise ValueError(
                f"group_size={size} and {slots} slots cannot cover {length} positions."
            )

    @staticmethod
    def validate_temperature(temperature: float | None) -> None:
        if temperature is not None and (
            type(temperature) not in (int, float)
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise ValueError("temperature must be finite and positive.")

    @classmethod
    def validate_method(cls, config: CompressionConfig) -> None:
        from emperor.compression._projection import TokenProjection

        if config.scorer_config is not None:
            cls.validate_scorer(
                config.scorer_config, config.feature_width, config.slot_budget
            )
            TokenProjection.VALIDATOR.validate_template(
                config.scorer_config, config.feature_width, config.slot_budget
            )

    @staticmethod
    def __validate_legacy_method(config: CompressionConfig) -> None:
        if config.selected_option is CompressionOptions.TOKEN_MIXER:
            if config.scorer_config is not None:
                raise ValueError("TOKEN_MIXER does not use scorer_config.")
        elif (
            config.compression_model_config is not None
            or config.decompression_model_config is not None
        ):
            raise ValueError(
                "SOFT_SLOT does not use TOKEN_MIXER compression or decompression models."
            )
        elif not config.requires_fixed_sequence and (
            config.share_parameters_flag or config.sequence_length is not None
        ):
            raise ValueError(
                "SOFT_SLOT with DECOMPRESS does not use sequence_length or channel sharing."
            )

    @staticmethod
    def validate_restoration(config: CompressionConfig) -> None:
        if config.restoration_option is not None and not isinstance(
            cast(object, config.restoration_option), RestorationOptions
        ):
            raise TypeError("restoration_option must be a RestorationOptions member.")
        if (
            config.generator_gate_flag is not None
            and type(config.generator_gate_flag) is not bool
        ):
            raise TypeError("generator_gate_flag must be a bool.")
        if config.restoration_option is RestorationOptions.PRESERVE_AND_APPEND:
            if config.axis is CompressionAxisOptions.FEATURE:
                raise ValueError("PRESERVE_AND_APPEND requires the SEQUENCE axis.")
            if config.decompression_model_config is not None:
                raise ValueError(
                    "PRESERVE_AND_APPEND does not use decompression_model_config."
                )
        elif config.generator_model_config is not None or config.generator_gate_flag:
            raise ValueError("Generator settings require PRESERVE_AND_APPEND.")

    @staticmethod
    def grouping_child_boundaries(config: CompressionConfig) -> dict[str, str]:
        return {
            "method_config": "branch",
            "decoder_config": "branch",
            "attention_config": "branch",
            "output_config": "branch",
            "similarity_model_config": "branch",
            "boundary_model_config": "branch",
            "scorer_config": "branch",
            "compression_model_config": "branch",
            "decompression_model_config": "branch",
            "generator_model_config": "branch",
        }

    @staticmethod
    def validate_grouping_scope(visit: ConfigurationVisit) -> None:
        augmentation = cast("AdaptiveParameterAugmentationConfig", visit.config)
        grouping = augmentation.grouping_config
        assert grouping is not None and grouping.scope is not None
        if (
            (not visit.row_scope or visit.expert_path is not None)
            and grouping.scope.name == "ROWS"
            and grouping.chunk_size != 1
        ):
            raise ValueError(f"{visit.path} ROWS grouping can mix independent images.")

    @staticmethod
    def validate_grouped_inputs(
        direct: tuple[ConfigBase, ...], sequence_length: int, *, batch_first: bool
    ) -> None:
        if direct:
            AdaptiveGroupingTraversal(
                direct, root="compressed block"
            ).validate_sequence_input(
                sequence_length=sequence_length,
                input_order="BATCH_FIRST" if batch_first else "SEQUENCE_FIRST",
            )

    @staticmethod
    def validate_input(
        state: LayerState, input_dim: int, axis: CompressionAxisOptions
    ) -> None:
        if axis is CompressionAxisOptions.SEQUENCE:
            for name in (
                "input_mask",
                "skip_mask",
                "attention_mask",
                "target_attention_mask",
                "key_padding_mask",
                "target_key_padding_mask",
                "cross_attention_mask",
                "encoder_padding_mask",
                "causal_prefix_flag",
            ):
                if (
                    name not in state.__dataclass_fields__
                    and getattr(state, name, None) is not None
                ):
                    raise ValueError(
                        f"SEQUENCE compression requires a state that declares {name}."
                    )
        if (
            getattr(state, "probabilities", None) is not None
            or getattr(state, "indices", None) is not None
        ):
            raise ValueError(
                "Compressed blocks must compute expert routing on their slot inputs."
            )
        if state.hidden.ndim < 2 or state.hidden.size(-1) != input_dim:
            raise ValueError(
                f"Compression requires a feature-last input with input_dim={input_dim}."
            )

    @staticmethod
    def validate_block_output(result: LayerState, slot_hidden: Tensor) -> None:
        if (
            not isinstance(getattr(result, "hidden", None), Tensor)
            or not hasattr(result, "loss")
            or result.hidden.shape != slot_hidden.shape
        ):
            raise ValueError(
                "A compressed block must preserve its slot sequence shape."
            )
        if (
            result.hidden.dtype != slot_hidden.dtype
            or result.hidden.device != slot_hidden.device
        ):
            raise ValueError(
                "A compressed block must preserve hidden dtype and device."
            )
        if getattr(result, "sequence_expansions", ()):
            raise ValueError(
                "Sequence expansion inside a compressed block has no token mapping."
            )

    @staticmethod
    def validate_decoder_capacity(
        compression: Compression, length: int, slots: int
    ) -> None:
        from emperor.compression._cross_attention import CrossAttentionDecoder

        decoder = compression.decoder
        if isinstance(decoder, CrossAttentionDecoder):
            decoder.VALIDATOR.validate_length(decoder.cfg, length, slots)

    @staticmethod
    def validate_fixed_sequence(
        compression: Compression,
        owner: nn.Module,
        state: LayerState,
        batch_first: bool,
        implicit_causal: bool,
        length: int | None,
    ) -> None:
        from emperor.compression._cross_attention import CrossAttentionDecoder

        decoder = compression.decoder
        if isinstance(decoder, CrossAttentionDecoder):
            axis = -2 if batch_first or state.hidden.ndim == 2 else 0
            decoder.VALIDATOR.validate_length(decoder.cfg, state.hidden.size(axis))
        if (
            compression.option is CompressionOptions.DYNAMIC_CHUNK
            and compression.contains_fixed_sequence(owner)
        ):
            raise ValueError("DYNAMIC_CHUNK cannot enclose fixed sequence compression.")
        error = None
        if not batch_first or state.hidden.ndim != 3:
            error = (
                "Fixed sequence compression requires batch-first [B, T, D] sequences."
            )
        elif implicit_causal or getattr(state, "causal_prefix_flag", False):
            error = "Fixed sequence compression does not support causal attention."
        elif getattr(state, "sequence_expansions", ()):
            error = "Fixed sequence compression does not support sequence expansion."
        else:
            for name in (
                "key_padding_mask",
                "target_key_padding_mask",
                "attention_mask",
                "target_attention_mask",
                "cross_attention_mask",
                "encoder_padding_mask",
            ):
                if getattr(state, name, None) is not None:
                    error = f"Fixed sequence compression does not support {name}."
                    break
            if error is None:
                for name in ("input_mask", "skip_mask"):
                    mask = getattr(state, name, None)
                    if mask is not None and not mask.all():
                        error = f"Fixed sequence compression does not support inactive rows in {name}."
                        break
        if error is not None and (
            length is not None or compression.contains_fixed_sequence(owner)
        ):
            raise ValueError(error)
        if length is not None and state.hidden.size(-2) != length:
            raise ValueError(
                f"Fixed sequence expected sequence_length={length}, "
                f"got {state.hidden.size(-2)}."
            )

    @staticmethod
    def validate_block_owner(owner: object) -> None:
        if not isinstance(owner, nn.Module):
            raise TypeError("Compression expects a module or one of its bound methods.")

    @staticmethod
    def validate_sequence_first_rank(state: LayerState, sequence_first: bool) -> None:
        if sequence_first and state.hidden.ndim > 3:
            raise ValueError("Sequence-first attention expects one batch dimension.")

    @staticmethod
    def validate_shared_cross_attention_mask(
        cross_mask: Tensor, shared_mask: Tensor
    ) -> None:
        if not torch.equal(cross_mask, shared_mask.expand_as(cross_mask)):
            raise ValueError(
                "Recurrent compression requires shared cross-attention source restrictions across target positions."
            )

    @staticmethod
    def validate_option(option: object) -> None:
        if option is not None and not isinstance(option, CompressionOptions):
            raise TypeError("Compression option must be a CompressionOptions member.")

    @staticmethod
    def validate_assignment(
        config: CompressionMethodConfig, name: str, value: object
    ) -> None:
        if name == "option":
            if value is not type(config).OPTION:
                raise ValueError("Cannot change a concrete compression method.")
        elif value is not None:
            raise ValueError(f"{type(config).__name__} does not accept {name}.")

    @classmethod
    def validate_overrides(cls, config: CompressionConfig, overrides: object) -> None:
        from emperor.compression._config import CompressionConfig

        if overrides is None:
            return
        if not isinstance(overrides, CompressionConfig):
            raise TypeError("Compression overrides must be a CompressionConfig.")
        if isinstance(overrides, CompressionMethodConfig) and type(
            overrides
        ) is not type(config):
            raise ValueError("Concrete overrides must match the compression method.")
        if isinstance(config, CompressionMethodConfig):
            for setting in fields(config):
                if not setting.init:
                    value = getattr(overrides, setting.name, None)
                    if value is not None:
                        cls.validate_assignment(config, setting.name, value)

    @staticmethod
    def validate_scorer(
        scorer_config: object, feature_dim: int, max_slots: int
    ) -> None:
        if not isinstance(scorer_config, LinearLayerConfig):
            raise TypeError(
                "Compression scorer_config must be a linear or adaptive linear config."
            )
        for name, expected in (
            ("input_dim", feature_dim),
            ("output_dim", max_slots),
        ):
            value = getattr(scorer_config, name)
            if value is not None and (type(value) is not int or value != expected):
                raise ValueError(
                    f"Compression scorer {name} must be {expected}, got {value}."
                )
