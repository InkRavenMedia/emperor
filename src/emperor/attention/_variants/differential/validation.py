import sys
from typing import TYPE_CHECKING, cast

import torch

from emperor.attention._validation import MultiHeadAttentionValidator

if TYPE_CHECKING:
    from emperor.attention._base import AttentionSettings, MultiHeadAttentionAbstract
    from emperor.attention._config import (
        DifferentialAttentionConfig,
        MultiHeadAttentionConfig,
    )
    from emperor.attention._runtime import MultiHeadAttentionInputs


class DifferentialAttentionValidator(MultiHeadAttentionValidator):
    OPTIONAL_FIELDS = MultiHeadAttentionValidator.OPTIONAL_FIELDS | {
        "layer_index",
        "rms_epsilon",
    }

    @classmethod
    def validate_head_divisibility(
        cls, model: "AttentionSettings | MultiHeadAttentionConfig"
    ) -> None:
        super().validate_head_divisibility(model)
        width = model.query_key_projection_dim or model.embedding_dim
        assert width is not None and model.num_heads is not None
        if width % (2 * model.num_heads):
            raise ValueError(
                "Differential attention requires even query/key width per head."
            )

    @classmethod
    def validate(cls, model: "AttentionSettings") -> None:
        super().validate(model)
        cfg = cast("DifferentialAttentionConfig", model.cfg)
        if cfg.layer_index is not None and (
            type(cfg.layer_index) is not int or not 0 <= cfg.layer_index <= sys.maxsize
        ):
            raise ValueError("layer_index must be a nonnegative platform index.")
        epsilon = cfg.rms_epsilon
        limits = torch.finfo(torch.float32)
        if epsilon is not None and (
            type(epsilon) not in (float, int)
            or not limits.tiny <= epsilon <= limits.max
        ):
            raise ValueError(
                "rms_epsilon must be positive, normal and finite in float32."
            )
        if model.dropout_probability != 0:
            raise ValueError(
                "Differential attention requires zero dropout_probability."
            )
        if cfg.relative_positional_embedding_config is not None:
            raise ValueError(
                "Differential attention does not support relative positional logits."
            )
        if (
            cfg.source_memory_flag
            or model.add_key_value_bias_flag
            or model.zero_attention_flag
        ):
            raise ValueError(
                "Differential attention does not support source memory, key/value bias or zero attention."
            )

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        super().validate_forward_inputs(model, attention_inputs)
        cls.validate_key_value_projection_shapes(
            attention_inputs.key, attention_inputs.value
        )
        if (
            attention_inputs.static_key is not None
            or attention_inputs.static_value is not None
        ):
            raise ValueError(
                "Differential attention does not support static keys or values."
            )
