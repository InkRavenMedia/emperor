from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import AdaptiveGroupingTraversal, ConfigurationVisit
from emperor.compression._options import (
    CompressionAxisOptions,
    CompressionOptions,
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
    from emperor.layers import LayerStackConfig, LayerState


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
    def validate_fixed_sequence(
        compression: Compression,
        owner: nn.Module,
        state: LayerState,
        batch_first: bool,
        implicit_causal: bool,
        length: int | None,
    ) -> None:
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
    def validate_token_mixer_option(option: object) -> None:
        if option is not CompressionOptions.TOKEN_MIXER:
            raise TypeError("Compression option must be a CompressionOptions member.")

    @staticmethod
    def validate_overrides(overrides: object) -> None:
        from emperor.compression._config import CompressionConfig

        if overrides is not None and not isinstance(overrides, CompressionConfig):
            raise TypeError("Compression overrides must be a CompressionConfig.")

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
            if value is not None and value != expected:
                raise ValueError(
                    f"Compression scorer {name} must be {expected}, got {value}."
                )


class TokenProjectionValidator:
    @classmethod
    def validate_projection(cls, config: ConfigBase, *, rows: int) -> None:
        for visit in ConfigurationVisit.walk(config, "TOKEN_MIXER or suffix generator"):
            child = visit.config
            if getattr(child, "compression_config", None) is not None:
                raise ValueError(
                    f"{visit.path} cannot recursively compress a projection."
                )
            mode = getattr(child, "routing_initialization_mode", None)
            if getattr(mode, "name", None) == "DISABLED":
                raise ValueError(f"{visit.path} cannot use external expert routing.")
            if (
                getattr(child, "compute_expert_mixture_flag", None) is False
                and getattr(child, "routing_width", None) != 1
            ):
                raise ValueError(f"{visit.path} must return one row per input.")
        stack = cast("LayerStackConfig", getattr(config, "stack_config", config))
        layer = getattr(stack, "layer_config", None)
        if stack is config:
            model = getattr(
                layer if layer is not None else config, "layer_model_config", None
            )
            if hasattr(model, "expert_model_config"):
                raise ValueError(
                    "TOKEN_MIXER and suffix generator experts require a MixtureOfExpertsModelConfig."
                )
            if model is not None and not isinstance(model, LinearLayerConfig):
                raise TypeError(
                    "TOKEN_MIXER and suffix generator layer templates require a linear projection."
                )
        if layer is not None:
            has_rectangular_layer = stack.input_dim != stack.output_dim or (
                stack.num_layers != 1 and stack.input_dim != stack.hidden_dim
            )
            gate = layer.gate_config
            needs_stable_width = gate is not None and not gate.parallel()
            if has_rectangular_layer and (layer.residual_config or needs_stable_width):
                raise ValueError(
                    "TOKEN_MIXER and suffix generation need stable dimensions for residuals and sequential gates."
                )
        AdaptiveGroupingTraversal(
            config, root="TOKEN_MIXER or suffix generator"
        ).validate_sequence_input(sequence_length=rows, input_order="BATCH_FIRST")

    @staticmethod
    def validate_output(output: object, vectors: Tensor, width: int) -> None:
        if (
            not isinstance(output, Tensor)
            or output.shape != (*vectors.shape[:2], width)
            or output.device != vectors.device
            or (
                output.dtype != vectors.dtype
                and not (
                    vectors.dtype == torch.float32
                    and torch.is_autocast_enabled(vectors.device.type)
                    and output.dtype == torch.get_autocast_dtype(vectors.device.type)
                )
            )
        ):
            raise ValueError(
                "Token-axis projections must preserve row layout, dtype and device "
                f"and produce width {width}."
            )

    @staticmethod
    def validate_projection_template(config: object) -> None:
        if (
            not isinstance(config, ConfigBase)
            or not {"input_dim", "output_dim"}.issubset(config.__dataclass_fields__)
            or not (
                isinstance(config, LinearLayerConfig)
                or callable(getattr(config.registry_owner(), "forward_sequence", None))
            )
        ):
            raise TypeError(
                "TOKEN_MIXER and suffix generation require a linear, layer stack, "
                "expert model or recurrent composition."
            )

    @staticmethod
    def validate_channel_sharing(shared: list[bool]) -> None:
        if shared and not any(shared):
            raise ValueError(
                "share_parameters_flag needs at least one adaptive linear projection."
            )

    @staticmethod
    def validate_shared_projection(projection: object) -> None:
        if not isinstance(projection, LinearLayerConfig):
            raise ValueError(
                "Channel sharing requires linear projections or linear stacks."
            )
