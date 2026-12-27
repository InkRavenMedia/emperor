from typing import TYPE_CHECKING, cast

from emperor.attention._config import SynthesizerAttentionConfig, SynthesizerModeOptions
from emperor.attention._validation import MultiHeadAttentionValidator

if TYPE_CHECKING:
    from emperor.attention._base import AttentionSettings, MultiHeadAttentionAbstract
    from emperor.attention._runtime import MultiHeadAttentionInputs


class SynthesizerValidator(MultiHeadAttentionValidator):
    PROJECTION_ROLES = (*MultiHeadAttentionValidator.PROJECTION_ROLES, "score")
    OPTIONAL_FIELDS = MultiHeadAttentionValidator.OPTIONAL_FIELDS | {
        "mode",
        "query_offset",
        "rank",
        "score_model_config",
        "average_attention_weights_flag",
        "return_attention_weights_flag",
    }

    @classmethod
    def validate(cls, model: "AttentionSettings") -> None:
        super().validate(model)
        cfg = cast(SynthesizerAttentionConfig, model.cfg)
        if cfg.mode is not None and not isinstance(
            cast(object, cfg.mode), SynthesizerModeOptions
        ):
            raise TypeError("mode requires a SynthesizerModeOptions member.")
        if (
            model.add_key_value_bias_flag
            or model.zero_attention_flag
            or cfg.relative_positional_embedding_config is not None
            or cfg.source_memory_flag
        ):
            raise ValueError(
                "Synthesizer does not support extra sources or relative QK scores."
            )
        if cfg.rank is not None and (
            cfg.mode is not SynthesizerModeOptions.FACTORIZED
            or type(cfg.rank) is not int
            or not 1
            <= cfg.rank
            <= min(model.target_sequence_length, model.source_sequence_length)
        ):
            raise ValueError(
                "rank must be a positive factorized dimension within both capacities."
            )
        if cfg.query_offset is not None and (
            type(cfg.query_offset) is not int
            or not 0 <= cfg.query_offset < model.target_sequence_length
        ):
            raise ValueError(
                "query_offset must be a nonnegative position within target capacity."
            )
        if cfg.mode is SynthesizerModeOptions.QUERY_CONDITIONED:
            if cfg.query_offset and not model.causal_attention_mask_flag:
                raise ValueError(
                    "query_offset is unused for noncausal query-conditioned scores."
                )
        elif model.query_key_projection_dim:
            raise ValueError("Position-only scores require query_key_projection_dim=0.")
        cls.validate_optional_flag(
            "return_attention_weights_flag", cfg.return_attention_weights_flag
        )
        cls.validate_optional_flag(
            "average_attention_weights_flag", cfg.average_attention_weights_flag
        )
        if cfg.average_attention_weights_flag and not cfg.return_attention_weights_flag:
            raise ValueError(
                "average_attention_weights_flag requires returned weights."
            )

    @classmethod
    def validate_forward_inputs(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        super().validate_forward_inputs(model, attention_inputs)
        if (
            attention_inputs.static_key is not None
            or attention_inputs.static_value is not None
        ):
            raise ValueError("Synthesizer does not support static KV.")
        if (
            model.causal_attention_mask_flag
            and cast(SynthesizerAttentionConfig, model.cfg).query_offset
            and (
                attention_inputs.query is attention_inputs.key
                or attention_inputs.query is attention_inputs.value
            )
        ):
            raise ValueError("Causal self-attention requires query_offset=0.")
        cls.validate_key_value_projection_shapes(
            attention_inputs.key, attention_inputs.value
        )

    @classmethod
    def validate_runtime_layout(
        cls,
        model: "MultiHeadAttentionAbstract",
        attention_inputs: "MultiHeadAttentionInputs",
    ) -> None:
        super().validate_runtime_layout(model, attention_inputs)
        layout = attention_inputs.runtime_layout
        assert layout is not None
        offset = cast(SynthesizerAttentionConfig, model.cfg).query_offset or 0
        if offset + layout.target_sequence_length > model.target_sequence_length:
            raise ValueError("query_offset plus query length exceeds target capacity.")
