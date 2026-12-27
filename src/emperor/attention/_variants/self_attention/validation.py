import math
import sys
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor.attention._config import (
    AttentionNormalizerOptions,
    AttentionScoreOptions,
    MultiHeadAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
)
from emperor.attention._validation import MultiHeadAttentionValidator
from emperor.layers import RecurrentCompositionConfig

if TYPE_CHECKING:
    from emperor.attention._base import AttentionSettings, MultiHeadAttentionAbstract
    from emperor.attention._runtime import MultiHeadAttentionInputs


class SelfAttentionValidator(MultiHeadAttentionValidator):
    OPTIONAL_FIELDS = MultiHeadAttentionValidator.OPTIONAL_FIELDS | {
        "num_key_value_heads",
        "score_mode",
        "cosine_scale",
        "rotary_base",
        "window_radius",
        "global_positions",
        "normalizer",
        "entmax_alpha",
    }

    @classmethod
    def validate(cls, model: "AttentionSettings") -> None:
        super().validate(model)
        if cast(SelfAttentionConfig, model.cfg).num_key_value_heads is None:
            cls.validate_self_attention_dimensions_equal(model)
        cls.validate_projection_strategy(model)
        config = cast(SelfAttentionConfig, model.cfg)
        cls.validate_window(config, model.target_sequence_length)
        cls.validate_normalizer(config)
        cls.validate_rotary_config(
            config,
            (model.query_key_projection_dim or model.embedding_dim) // model.num_heads,
        )

    @classmethod
    def validate_nested_configurations(cls, cfg: MultiHeadAttentionConfig) -> None:
        super().validate_nested_configurations(cfg)
        config = cast(SelfAttentionConfig, cfg)
        groups = config.num_key_value_heads
        if groups is not None:
            if (
                type(groups) is not int
                or groups <= 0
                or cast(int, cfg.num_heads) % groups
            ):
                raise ValueError(
                    "num_key_value_heads must be a positive integer dividing num_heads."
                )
            if (
                config.add_key_value_bias_flag
                or config.zero_attention_flag
                or config.source_memory_flag
            ):
                raise ValueError(
                    "Explicit num_key_value_heads cannot use synthetic or memory sources."
                )
        mode = config.score_mode
        if mode is not None and not isinstance(
            cast(object, mode), AttentionScoreOptions
        ):
            raise TypeError("score_mode must be an AttentionScoreOptions member.")
        if (
            mode is AttentionScoreOptions.COSINE
            and config.relative_positional_embedding_config is not None
        ):
            raise ValueError("Cosine scores cannot use relative positional logits.")
        scale = config.cosine_scale
        if scale is not None and (
            mode is not AttentionScoreOptions.COSINE
            or type(scale) not in (int, float)
            or not torch.finfo(cast(torch.dtype, config.target_dtype)).tiny
            <= scale
            <= 100
        ):
            raise ValueError(
                "cosine_scale requires COSINE and a normal positive initial value "
                "representable in target_dtype and no greater than 100."
            )

    @classmethod
    def validate_grouped_visibility(cls, model: "AttentionSettings", path: str) -> None:
        super().validate_grouped_visibility(model, path)
        if cast(SelfAttentionConfig, model.cfg).window_radius is not None:
            raise ValueError(
                f"{path} cannot share grouped context across attention windows."
            )

    @staticmethod
    def validate_window(config: SelfAttentionConfig, capacity: int) -> None:
        radius = config.window_radius
        positions = config.global_positions
        if radius is None:
            if positions is not None:
                raise ValueError("global_positions requires window_radius.")
            return
        if type(radius) is not int or radius < 0:
            raise ValueError("window_radius must be a nonnegative integer.")
        if (
            config.source_memory_flag
            or config.add_key_value_bias_flag
            or config.zero_attention_flag
        ):
            raise ValueError(
                "A local window cannot include synthetic or memory positions."
            )
        if positions is not None and (
            not isinstance(cast(object, positions), tuple)
            or any(
                type(index) is not int or not 0 <= index < capacity
                for index in positions
            )
            or len(set(positions)) != len(positions)
        ):
            raise ValueError(
                "global_positions must be a tuple of distinct indices within target capacity."
            )

    @staticmethod
    def validate_normalizer(config: SelfAttentionConfig) -> None:
        if config.normalizer is not None and not isinstance(
            cast(object, config.normalizer), AttentionNormalizerOptions
        ):
            raise TypeError("normalizer must be an AttentionNormalizerOptions member.")
        alpha = config.entmax_alpha
        if alpha is not None and (
            config.normalizer is not AttentionNormalizerOptions.ENTMAX
            or type(alpha) not in (int, float)
            or not 1 <= alpha <= 2
        ):
            raise ValueError(
                "entmax_alpha requires ENTMAX and a finite number in [1, 2]."
            )

    @staticmethod
    def validate_rotary_config(config: SelfAttentionConfig, head_dim: int) -> None:
        base = cast(object, config.rotary_base)
        if base is None:
            return
        if (
            isinstance(base, bool)
            or not isinstance(base, (int, float))
            or not 0 < base <= sys.float_info.max
        ):
            raise ValueError("rotary_base must be finite and positive")
        if head_dim % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        if base < 1 and head_dim > 2:
            # The last pair has the highest frequency when the base is below one.
            last_position = max(1, (config.target_sequence_length or 1) - 1)
            log_frequency = -math.log(base) * ((head_dim - 2) / head_dim)
            if log_frequency + math.log(last_position) >= math.log(sys.float_info.max):
                raise ValueError("rotary_base exceeds the supported angle range.")
        if config.relative_positional_embedding_config is not None:
            raise ValueError("RoPE cannot be combined with relative positional logits")
        if config.zero_attention_flag or config.add_key_value_bias_flag:
            raise ValueError("RoPE does not support synthetic key/value positions")

    @staticmethod
    def validate_projection_strategy(
        model: "AttentionSettings",
    ) -> None:
        projection_strategy = cast(SelfAttentionConfig, model.cfg).projection_strategy
        if not isinstance(
            model.cfg.projection_model_config,
            RecurrentCompositionConfig,
        ):
            return
        output_multipliers = {
            SelfAttentionProjectionStrategy.FUSED: 3,
            SelfAttentionProjectionStrategy.FUSED_KEY_VALUE: 2,
        }
        if projection_strategy in output_multipliers:
            output_multiplier = output_multipliers[projection_strategy]
            raise ValueError(
                "Self-attention with RecurrentCompositionConfig requires "
                "projection_strategy=SelfAttentionProjectionStrategy.SEPARATE; "
                f"the {projection_strategy.name} strategy changes embedding_dim "
                f"to {output_multiplier} * embedding_dim."
            )

    @staticmethod
    def validate_self_attention_dimensions_equal(
        model: "AttentionSettings",
    ) -> None:
        query_key_projection_dim = model.query_key_projection_dim or model.embedding_dim
        value_projection_dim = model.value_projection_dim or model.embedding_dim
        if not (
            query_key_projection_dim == value_projection_dim == model.embedding_dim
        ):
            raise RuntimeError(
                "Self attention requires query_key_projection_dim, "
                "value_projection_dim, and embedding_dim to be equal, but got "
                f"query_key_projection_dim={model.query_key_projection_dim}, "
                f"value_projection_dim={model.value_projection_dim}, "
                f"embedding_dim={model.embedding_dim}."
            )

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        super().validate_forward_inputs(model, attention_inputs)
        config = cast(SelfAttentionConfig, model.cfg)
        if config.num_key_value_heads is not None and (
            attention_inputs.static_key is not None
            or attention_inputs.static_value is not None
        ):
            raise ValueError(
                "Explicit num_key_value_heads does not support static keys or values."
            )
        if config.window_radius is not None and (
            attention_inputs.query is not attention_inputs.key
            or attention_inputs.key is not attention_inputs.value
            or attention_inputs.static_key is not None
            or attention_inputs.static_value is not None
        ):
            raise ValueError(
                "A local window requires shared self-attention inputs without static keys or values."
            )
        if config.rotary_base is not None:
            if (
                attention_inputs.static_key is not None
                or attention_inputs.static_value is not None
            ):
                raise ValueError(
                    "RoPE requires full sequences; static KV positions are unsupported"
                )
            if attention_inputs.query is not attention_inputs.key:
                raise ValueError(
                    "RoPE requires self-attention over the same full sequence"
                )
        cls.validate_key_value_identity(
            attention_inputs.key,
            attention_inputs.value,
        )
        cls.validate_fused_projection_inputs(
            model,
            attention_inputs.query,
            attention_inputs.key,
        )

    @staticmethod
    def validate_fused_projection_inputs(
        model: "MultiHeadAttentionAbstract",
        query: Tensor,
        key: Tensor,
    ) -> None:
        if (
            cast(SelfAttentionConfig, model.cfg).projection_strategy
            == SelfAttentionProjectionStrategy.FUSED
            and query is not key
        ):
            raise RuntimeError(
                "SelfAttentionProjectionStrategy.FUSED requires query, key, and "
                "value to be the same tensor; use FUSED_KEY_VALUE when query and "
                "context differ."
            )

    @staticmethod
    def validate_key_value_identity(key: Tensor, value: Tensor) -> None:
        if key is not value:
            raise RuntimeError(
                "Self attention requires the key and value to be the same tensor."
            )

    @staticmethod
    def validate_separate_projection_strategy(projection_strategy: object) -> None:
        if projection_strategy != SelfAttentionProjectionStrategy.SEPARATE:
            raise ValueError(
                "projection_strategy must be FUSED, FUSED_KEY_VALUE, or "
                "SEPARATE for "
                f"SelfAttentionProjector, got {projection_strategy!r}."
            )

    @staticmethod
    def validate_initialized_separate_strategy(projection_strategy: object) -> None:
        if projection_strategy != SelfAttentionProjectionStrategy.SEPARATE:
            raise AssertionError(
                "projection_strategy was validated during construction."
            )
