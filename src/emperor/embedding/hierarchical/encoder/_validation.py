from collections.abc import Iterator, Sequence

import torch
from torch import Tensor

from emperor.config import ConfigBase
from emperor.embedding.hierarchical import END_OF_DOCUMENT, END_OF_TOKEN
from emperor.embedding.hierarchical._config_tree import ByteConfigTree
from emperor.embedding.hierarchical._stack_validation import ByteStackValidator
from emperor.embedding.hierarchical.encoder._config import (
    HierarchicalByteEmbeddingConfig,
)
from emperor.layers import RecurrentCompositionConfig


class HierarchicalByteEmbeddingValidator(ByteStackValidator):
    POSITION_TYPE_ERROR = (
        "byte_position_config must configure learned or sinusoidal text positions"
    )
    POSITION_PADDING_ERROR = (
        "byte_position_config.padding_idx must be None; every byte and [W] is real"
    )

    @staticmethod
    def validate_token_bytes(
        token_bytes: bytes, location: str, max_token_bytes: int
    ) -> None:
        token_byte_count = len(token_bytes)
        if END_OF_TOKEN in token_bytes or END_OF_DOCUMENT in token_bytes:
            raise ValueError(f"{location} must not contain reserved control symbols")
        if token_byte_count > max_token_bytes:
            raise ValueError(
                f"{location} contains {token_byte_count} UTF-8 bytes; "
                f"max_token_bytes is {max_token_bytes}"
            )

    @staticmethod
    def validate_token_group_sizes(token_groups, max_group_tokens) -> None:
        for byte_length, token_group in token_groups.items():
            group_token_count = len(token_group)
            if group_token_count > max_group_tokens:
                raise ValueError(
                    f"{group_token_count} tokens with {byte_length} UTF-8 bytes exceed encoder "
                    f"batch_size bound {max_group_tokens}"
                )

    @staticmethod
    def validate_config_types(cfg, overrides) -> None:
        if not isinstance(cfg, HierarchicalByteEmbeddingConfig):
            raise TypeError("cfg must be HierarchicalByteEmbeddingConfig")
        if overrides is not None and not isinstance(
            overrides, HierarchicalByteEmbeddingConfig
        ):
            raise TypeError("overrides must be HierarchicalByteEmbeddingConfig or None")

    @classmethod
    def validate_encoder_config(cls, cfg: HierarchicalByteEmbeddingConfig) -> None:
        for name in ("byte_embedding_dim", "output_dim", "max_token_bytes"):
            cls.validate_positive_integer(getattr(cfg, name), name)
        for name in ("encoder_config", "projection_config"):
            if not isinstance(getattr(cfg, name), ConfigBase):
                raise TypeError(f"{name} must be a supplied ConfigBase configuration")
        cls.validate_independence(cfg)

    @staticmethod
    def validate_encoder_attention_present(batch_bounds: list[int]) -> None:
        if not batch_bounds:
            raise ValueError(
                "encoder_config requires a byte-attention encoder with explicit batch_first_flag"
            )

    @staticmethod
    def validate_encoder_stack(encoder_config: object, encoder_stack: object) -> None:
        if not isinstance(encoder_stack, ConfigBase) or not hasattr(
            encoder_config, "decoder_stack_config"
        ):
            raise TypeError(
                "encoder_config must supply an encoder-only Transformer configuration"
            )
        if getattr(encoder_config, "decoder_stack_config", None) is not None:
            raise ValueError(
                "encoder_config must be encoder-only (decoder_stack_config=None)"
            )

    @staticmethod
    def validate_encoder_attention(
        attention_config: ConfigBase, config_path: str
    ) -> None:
        if getattr(attention_config, "batch_first_flag", None) is not True:
            raise ValueError(f"{config_path}.batch_first_flag must explicitly be True")
        if getattr(attention_config, "causal_attention_mask_flag", None) is not False:
            raise ValueError(
                f"{config_path}.causal_attention_mask_flag must be False for bidirectional byte attention"
            )

    @classmethod
    def _byte_attention_paths(cls, tree: ByteConfigTree) -> Iterator[str]:
        config = tree.config
        if not isinstance(config, ConfigBase):
            return
        if hasattr(config, "attention_config") and hasattr(
            config, "feed_forward_config"
        ):
            yield f"{tree.path}.attention_config"
            return
        for name in (
            "encoder_stack_config",
            "layer_config",
            "layer_model_config",
            "block_config",
            "high_block_config",
            "low_block_config",
        ):
            yield from cls._byte_attention_paths(tree.optional_child(name))

    @classmethod
    def validate_independence(cls, cfg: HierarchicalByteEmbeddingConfig) -> None:
        encoder = ByteConfigTree(cfg.encoder_config, "hierarchical.encoder_config")
        attention_paths = set(cls._byte_attention_paths(encoder))
        for path, child in ByteConfigTree(cfg, "hierarchical").items():
            if hasattr(child, "batch_first_flag") and path not in attention_paths:
                raise ValueError(
                    f"{path}: attention is only supported on the byte encoder sequence axis"
                )
            for name in (
                "memory_config",
                "shared_memory_config",
                "context_config",
                "grouping_config",
                "token_sampler_config",
            ):
                if getattr(child, name, None) is not None:
                    raise ValueError(
                        f"{path}.{name} must be None to preserve independent tokens"
                    )
            if hasattr(child, "capacity_factor") and child.capacity_factor != 0.0:
                raise ValueError(
                    f"{path}.capacity_factor must be 0.0 to disable batch-dependent dropping"
                )
            if isinstance(child, RecurrentCompositionConfig):
                if getattr(child, "sampler_config", None) is not None:
                    raise ValueError(
                        f"{path}.sampler_config must be None; token selection can couple independent rows"
                    )

    @staticmethod
    def validate_forward_inputs(token_texts: object, attention_mask: object) -> None:
        if not isinstance(token_texts, Sequence) or isinstance(
            token_texts, (str, bytes)
        ):
            raise TypeError("token_texts must be a rectangular sequence of token rows")
        if not token_texts:
            raise ValueError(
                "token_texts must have nonempty batch and token dimensions"
            )
        token_count = None
        for batch_index, row in enumerate(token_texts):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                raise TypeError(
                    f"token_texts row {batch_index} must be a sequence of str"
                )
            if not row:
                raise ValueError("token_texts must have nonempty token rows")
            if token_count is None:
                token_count = len(row)
            if len(row) != token_count:
                raise ValueError("token_texts must be rectangular")
            for token_index, token in enumerate(row):
                if not isinstance(token, (str, bytes)):
                    raise TypeError(
                        f"token_texts[{batch_index}][{token_index}] must be str or raw bytes"
                    )
        shape = (len(token_texts), token_count)
        if attention_mask is not None:
            if not isinstance(attention_mask, Tensor):
                raise TypeError("attention_mask must be a Tensor or None")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must use torch.bool (True means valid)")
            if tuple(attention_mask.shape) != shape:
                raise ValueError(f"attention_mask must have shape {shape}")
