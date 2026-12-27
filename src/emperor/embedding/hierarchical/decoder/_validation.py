import math
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.config import ConfigBase
from emperor.embedding.hierarchical import END_OF_DOCUMENT, END_OF_TOKEN, OUTPUT_SYMBOLS
from emperor.embedding.hierarchical._config_tree import ByteConfigTree
from emperor.embedding.hierarchical._stack_validation import ByteStackValidator
from emperor.layers import RecurrentCompositionConfig

from ._config import HierarchicalByteDecoderConfig
from ._records import (
    ByteGenerationOptions,
)

if TYPE_CHECKING:
    from typing import Protocol

    class _DecoderLayer(Protocol):
        cross_attention_config: object


_INTEGER_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}


class HierarchicalByteGenerationValidator:
    @staticmethod
    def validate_options(options: object) -> None:
        if not isinstance(options, ByteGenerationOptions):
            raise TypeError("options must be ByteGenerationOptions")
        if type(options.do_sample) is not bool:
            raise TypeError("do_sample must be a bool")
        if type(options.constrain_utf8) is not bool:
            raise TypeError("constrain_utf8 must be a bool")
        if not math.isfinite(options.temperature) or options.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if options.top_k is not None and (
            type(options.top_k) is not int or not 1 <= options.top_k <= OUTPUT_SYMBOLS
        ):
            raise ValueError("top_k must be None or an integer from 1 through 256")
        if not math.isfinite(options.top_p) or not 0 < options.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if options.seed is not None and type(options.seed) is not int:
            raise TypeError("seed must be an integer or None")

    @staticmethod
    def validate_prefix_type(prefix: object) -> None:
        if not isinstance(prefix, (str, bytes)):
            raise TypeError("prefix must be a UTF-8 string or raw bytes")

    @staticmethod
    def validate_prefix_bytes(prefix_bytes: bytearray, max_token_bytes: int) -> None:
        if len(prefix_bytes) > max_token_bytes:
            raise ValueError("prefix exceeds max_token_bytes")
        if END_OF_TOKEN in prefix_bytes or END_OF_DOCUMENT in prefix_bytes:
            raise ValueError("prefix must not contain reserved control symbols")

    @staticmethod
    def validate_byte_budget(max_new_bytes: object) -> None:
        if type(max_new_bytes) is not int or max_new_bytes < 0:
            raise ValueError("max_new_bytes must be a non-negative integer")

    @staticmethod
    def validate_conditioning(conditioning: object, conditioning_dim: int) -> None:
        if not isinstance(conditioning, Tensor) or conditioning.shape != (
            conditioning_dim,
        ):
            raise ValueError("conditioning must have shape [conditioning_dim]")

    @staticmethod
    def validate_logits(logits: Tensor) -> None:
        if not torch.isfinite(logits).all():
            raise ValueError("generation requires finite decoder logits")


class HierarchicalByteDecoderValidator(
    HierarchicalByteGenerationValidator, ByteStackValidator
):
    POSITION_TYPE_ERROR = (
        "byte_position_config must supply learned or sinusoidal text positions"
    )
    POSITION_PADDING_ERROR = (
        "byte_position_config.padding_idx must be None; all positions are real"
    )

    @staticmethod
    def validate_prefix_group_sizes(
        selected_byte_lengths: Tensor, max_group_tokens: int
    ) -> None:
        counts = selected_byte_lengths.bincount()
        oversized = (counts > max_group_tokens).nonzero().flatten()
        if oversized.numel():
            byte_length = int(oversized[0])
            group_token_count = int(counts[byte_length])
            raise ValueError(
                f"{group_token_count} prefixes with {byte_length} bytes exceed decoder "
                f"batch_size bound {max_group_tokens}"
            )

    @staticmethod
    def validate_config_types(cfg: object, overrides: object) -> None:
        if not isinstance(cfg, HierarchicalByteDecoderConfig):
            raise TypeError("cfg must be HierarchicalByteDecoderConfig")
        if overrides is not None and not isinstance(
            overrides, HierarchicalByteDecoderConfig
        ):
            raise TypeError("overrides must be HierarchicalByteDecoderConfig or None")

    @classmethod
    def validate_decoder_config(cls, cfg: HierarchicalByteDecoderConfig) -> None:
        for name in ("conditioning_dim", "byte_embedding_dim", "max_token_bytes"):
            cls.validate_positive_integer(getattr(cfg, name), name)
        for name in (
            "decoder_config",
            "conditioning_projection_config",
            "output_projection_config",
        ):
            if not isinstance(getattr(cfg, name), ConfigBase):
                raise TypeError(f"{name} must be a supplied ConfigBase configuration")

    @staticmethod
    def validate_decoder_attention_present(batch_bounds: list[int]) -> None:
        if not batch_bounds:
            raise ValueError(
                "decoder_config requires causal byte attention with explicit batch_first_flag"
            )

    @staticmethod
    def validate_decoder_stack(decoder_config: object, decoder_stack: object) -> None:
        if not isinstance(decoder_stack, ConfigBase) or not hasattr(
            decoder_config, "encoder_stack_config"
        ):
            raise TypeError(
                "decoder_config must supply a decoder-only Transformer configuration"
            )
        if getattr(decoder_config, "encoder_stack_config", None) is not None:
            raise ValueError(
                "decoder_config must be decoder-only (encoder_stack_config=None)"
            )

    @staticmethod
    def validate_prefix_conditioning(
        child_config: ConfigBase, config_path: str
    ) -> None:
        if cast("_DecoderLayer", child_config).cross_attention_config is not None:
            raise ValueError(
                f"{config_path}.cross_attention_config must be None; conditioning is a prefix"
            )

    @staticmethod
    def validate_decoder_attention(
        attention_config: ConfigBase, config_path: str, allowed_paths: set[str]
    ) -> None:
        relative_path = config_path.removeprefix("hierarchical.")
        if relative_path not in allowed_paths:
            raise ValueError(
                f"{config_path}: attention is only supported on the decoder byte sequence axis"
            )
        if getattr(attention_config, "batch_first_flag", None) is not True:
            raise ValueError(f"{config_path}.batch_first_flag must explicitly be True")
        if getattr(attention_config, "causal_attention_mask_flag", None) is not True:
            raise ValueError(f"{config_path}.causal_attention_mask_flag must be True")

    @staticmethod
    def validate_independence(cfg: HierarchicalByteDecoderConfig) -> None:
        for path, child in ByteConfigTree(cfg, "hierarchical").items():
            for name in (
                "memory_config",
                "shared_memory_config",
                "context_config",
                "grouping_config",
                "token_sampler_config",
            ):
                if getattr(child, name, None) is not None:
                    raise ValueError(
                        f"{path}.{name} must be None to preserve independent causal tokens"
                    )
            if hasattr(child, "capacity_factor") and child.capacity_factor != 0.0:
                raise ValueError(
                    f"{path}.capacity_factor must be 0.0 to disable batch-dependent dropping"
                )
            if isinstance(child, RecurrentCompositionConfig):
                if getattr(child, "sampler_config", None) is not None:
                    raise ValueError(f"{path}.sampler_config must be None")

    @classmethod
    def validate_prefix_tensors(
        cls, prefixes: object, lengths: object, mask: object, batch_shape: torch.Size
    ) -> None:
        cls._validate_prefix_tensor(prefixes, batch_shape)
        cls._validate_length_tensor(lengths, batch_shape)
        cls._validate_attention_mask(mask, batch_shape)

    @staticmethod
    def validate_conditioning_tensor(
        cfg: HierarchicalByteDecoderConfig, conditioning: object, device: torch.device
    ) -> None:
        if (
            not isinstance(conditioning, Tensor)
            or conditioning.ndim != 3
            or not conditioning.is_floating_point()
        ):
            raise TypeError(
                "conditioning must be a floating [batch, tokens, conditioning_dim] tensor"
            )
        if (
            min(conditioning.shape[:2]) <= 0
            or conditioning.shape[-1] != cfg.conditioning_dim
        ):
            raise ValueError(
                "conditioning must have nonempty batch/token dimensions and configured conditioning_dim"
            )
        if conditioning.device != device:
            raise ValueError("conditioning must be on the decoder device")

    @staticmethod
    def _validate_prefix_tensor(
        byte_prefix_ids: object, batch_shape: torch.Size
    ) -> None:
        if (
            not isinstance(byte_prefix_ids, Tensor)
            or byte_prefix_ids.ndim != 3
            or byte_prefix_ids.dtype not in _INTEGER_DTYPES
        ):
            raise TypeError(
                "byte_prefix_ids must be an integer [batch, tokens, bytes] tensor"
            )
        if byte_prefix_ids.shape[:2] != batch_shape:
            raise ValueError(
                "byte_prefix_ids must share conditioning batch/token dimensions"
            )

    @staticmethod
    def _validate_length_tensor(byte_lengths: object, batch_shape: torch.Size) -> None:
        if (
            not isinstance(byte_lengths, Tensor)
            or byte_lengths.dtype not in _INTEGER_DTYPES
        ):
            raise TypeError("byte_lengths must be an integer tensor")
        if byte_lengths.shape != batch_shape:
            raise ValueError("byte_lengths must have shape [batch, tokens]")

    @staticmethod
    def _validate_attention_mask(
        attention_mask: object, batch_shape: torch.Size
    ) -> None:
        if attention_mask is None:
            return
        if not isinstance(attention_mask, Tensor) or attention_mask.dtype != torch.bool:
            raise TypeError("attention_mask must be a bool tensor (True means valid)")
        if attention_mask.shape != batch_shape:
            raise ValueError("attention_mask must have shape [batch, tokens]")

    @classmethod
    def validate_active_prefixes(
        cls,
        cfg: HierarchicalByteDecoderConfig,
        byte_prefix_ids: Tensor,
        byte_lengths: Tensor,
        attention_mask: Tensor,
        *,
        max_group_tokens: int | None = None,
    ) -> None:
        valid_lengths = byte_lengths[attention_mask]
        maximum_prefix_length = min(
            byte_prefix_ids.shape[-1], cast(int, cfg.max_token_bytes)
        )
        invalid_lengths = (valid_lengths < 0) | (valid_lengths > maximum_prefix_length)
        if bool(invalid_lengths.any()):
            raise ValueError(
                "valid byte_lengths must fit byte_prefix_ids and max_token_bytes"
            )
        byte_positions = torch.arange(
            byte_prefix_ids.shape[-1], device=byte_prefix_ids.device
        )
        valid_byte_positions = byte_positions < byte_lengths.unsqueeze(-1)
        valid_byte_mask = attention_mask.unsqueeze(-1) & valid_byte_positions
        valid_bytes = byte_prefix_ids[valid_byte_mask]
        invalid_bytes = (
            (valid_bytes < 0)
            | (valid_bytes >= OUTPUT_SYMBOLS)
            | (valid_bytes == END_OF_TOKEN)
            | (valid_bytes == END_OF_DOCUMENT)
        )
        if bool(invalid_bytes.any()):
            raise ValueError(
                "valid byte_prefix_ids must contain byte values excluding reserved controls"
            )
        if max_group_tokens is not None:
            cls.validate_prefix_group_sizes(valid_lengths, max_group_tokens)
