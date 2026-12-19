from __future__ import annotations

from typing import TYPE_CHECKING, cast

from torch import Tensor

from emperor._validation import AdaptiveGroupingTraversal
from emperor.compression._options import (
    CompressionAxisOptions,
    CompressionOptions,
    RestorationOptions,
)

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters import (
        AdaptiveParameterAugmentationConfig,
    )
    from emperor.compression._config import CompressionConfig
    from emperor.config import ConfigBase
    from emperor.layers import LayerState


class CompressionValidator:
    @classmethod
    def validate(cls, config: CompressionConfig) -> None:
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
        cls.__validate_method(config)
        if config.axis is CompressionAxisOptions.FEATURE:
            if config.max_slots > config.input_dim:
                raise ValueError("FEATURE max_slots cannot exceed input_dim.")
            if config.sequence_length is not None or config.share_parameters_flag:
                raise ValueError(
                    "FEATURE does not use sequence_length or channel sharing."
                )
        if config.requires_fixed_sequence and (
            type(config.sequence_length) is not int
            or config.sequence_length < config.max_slots
        ):
            raise ValueError(
                "TOKEN_MIXER and PRESERVE_AND_APPEND require an integer sequence_length >= max_slots."
            )

    @staticmethod
    def __validate_method(config: CompressionConfig) -> None:
        if config.option is CompressionOptions.TOKEN_MIXER:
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
        """Check restoration controls before package builders bind physical lengths."""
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
        # Each projection and scorer operates on its own physical row layout.
        return {
            "scorer_config": "branch",
            "compression_model_config": "branch",
            "decompression_model_config": "branch",
            "generator_model_config": "branch",
        }

    @staticmethod
    def direct_groupings(config: object) -> tuple[ConfigBase, ...]:
        visits = AdaptiveGroupingTraversal(config, root="compressed block").visits()
        direct: list[ConfigBase] = []
        for visit in visits:
            augmentation = cast("AdaptiveParameterAugmentationConfig", visit.config)
            grouping = augmentation.grouping_config
            assert grouping is not None and grouping.scope is not None
            if (
                (not visit.row_scope or visit.expert_path is not None)
                and grouping.scope.name == "ROWS"
                and grouping.chunk_size != 1
            ):
                raise ValueError(
                    f"{visit.path} ROWS grouping can mix independent images."
                )
            if not visit.row_scope:
                direct.append(augmentation)
        return tuple(direct)

    @staticmethod
    def validate_input(
        state: LayerState, input_dim: int, axis: CompressionAxisOptions
    ) -> None:
        if axis is CompressionAxisOptions.SEQUENCE:
            # Prefix selection and restored slots rebuild dataclass states.
            # Ad-hoc attributes are absent from those constructors.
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
    def fixed_sequence_error(
        state: LayerState, batch_first: bool, implicit_causal: bool
    ) -> str | None:
        if not batch_first or state.hidden.ndim != 3:
            return (
                "Fixed sequence compression requires batch-first [B, T, D] sequences."
            )
        if implicit_causal or getattr(state, "causal_prefix_flag", False):
            return "Fixed sequence compression does not support causal attention."
        if getattr(state, "sequence_expansions", ()):
            return "Fixed sequence compression does not support sequence expansion."
        for name in (
            "key_padding_mask",
            "target_key_padding_mask",
            "attention_mask",
            "target_attention_mask",
            "cross_attention_mask",
            "encoder_padding_mask",
        ):
            if getattr(state, name, None) is not None:
                return f"Fixed sequence compression does not support {name}."
        for name in ("input_mask", "skip_mask"):
            mask = getattr(state, name, None)
            if mask is not None and not mask.all():
                return f"Fixed sequence compression does not support inactive rows in {name}."
        return None
