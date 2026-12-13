"""Validation at the Transformer and individual layer entry points."""

from dataclasses import replace
from typing import TYPE_CHECKING, Protocol, cast

from torch import Tensor

from emperor._validation import current_recurrent_batch_first
from emperor.attention import (
    IndependentAttentionConfig,
    MixerAttentionConfig,
    SelfAttentionConfig,
    SoftMixtureAttentionConfig,
    SparseTopKAttentionConfig,
)
from emperor.config import ConfigBase
from emperor.nn import Module
from emperor.transformer._config import TransformerEncoderLayerConfig
from emperor.transformer._grouping import GroupedConsumers
from emperor.transformer._topology import (
    TransformerLayout,
    TransformerTopologyValidator,
    validate_attention_geometry,
)

if TYPE_CHECKING:
    from emperor.transformer._config import (
        DecoderSelfAttentionConfig,
        TransformerDecoderLayerConfig,
    )
    from emperor.transformer._layers import (
        TransformerDecoderLayer,
        TransformerEncoderLayer,
    )
    from emperor.transformer._model import Transformer

    class _AttentionInputs(Protocol):
        batch_first_flag: bool | None

        def validate_attention_masks(
            self,
            query: Tensor,
            source: Tensor,
            key_padding_mask: Tensor | None,
            attention_mask: Tensor | None,
        ) -> None: ...


def validate_config_family(
    cfg: object, overrides: object, expected: type[ConfigBase]
) -> None:
    if not isinstance(cfg, expected):
        raise TypeError(f"cfg must be {expected.__name__}")
    if overrides is not None and not isinstance(overrides, expected):
        raise TypeError(f"overrides must be {expected.__name__} or None")


def _batch_first(hidden: Tensor, explicit: bool | None) -> bool:
    if explicit is not None:
        return explicit
    if hidden.ndim != 3:
        return False
    layout = current_recurrent_batch_first()
    if layout is None:
        raise ValueError(
            "Batched attention requires batch_first_flag or an explicit "
            "enclosing recurrent layout."
        )
    return layout


class TransformerValidator(TransformerTopologyValidator):
    OPTIONAL_FIELDS = {
        "cross_attention_config",
        "residual_config",
        "normalization",
    }

    @classmethod
    def validate_transformer(cls, model: "Transformer") -> TransformerLayout:
        encoder_layers, decoder_layers = cls._validate_stacks(model)
        # A bad decoder must not consume the encoder's initialization draws.
        for layer in (*encoder_layers, *decoder_layers):
            cls._validate_layer_template(layer)
        return cls._resolve_layout(encoder_layers, decoder_layers)

    @classmethod
    def validate_encoder_layer(
        cls, model: "TransformerEncoderLayer"
    ) -> GroupedConsumers:
        return cls._validate_layer_template(model.cfg)

    @classmethod
    def validate_decoder_layer(
        cls, model: "TransformerDecoderLayer"
    ) -> GroupedConsumers:
        return cls._validate_layer_template(model.cfg)

    @classmethod
    def _validate_layer_template(
        cls,
        cfg: "TransformerDecoderLayerConfig | TransformerEncoderLayerConfig",
    ) -> GroupedConsumers:
        width = cast(int, cfg.embedding_dim)
        cls._validate_layer_config(cfg, width)
        if isinstance(cfg, TransformerEncoderLayerConfig):
            attention = cls._validate_self_attention(
                cfg.attention_config, "attention_config"
            )
            return cls._validate_consumers(cfg, width, attention)

        attention = cls._validate_self_attention(
            cfg.self_attention_config, "self_attention_config"
        )
        cross = cfg.cross_attention_config
        cls._validate_decoder_cross_attention_config(cross)
        if cross is not None:
            cls._validate_decoder_layouts(
                attention.batch_first_flag, cross.batch_first_flag
            )
        return cls._validate_consumers(cfg, width, attention, cross)

    @classmethod
    def _validate_layer_config(
        cls,
        cfg: "TransformerDecoderLayerConfig | TransformerEncoderLayerConfig",
        embedding_dim: int,
    ) -> None:
        cls.validate_required_fields(cfg)
        cls.validate_field_types(cfg)
        cls.validate_dimensions(embedding_dim=embedding_dim)
        cls._validate_layer_norm_position(cfg.layer_norm_position)

    @staticmethod
    def _validate_decoder_layouts(target: bool | None, cross: bool | None) -> None:
        if target is not None and cross is not None and target != cross:
            raise ValueError(
                "Decoder self-attention and cross-attention must agree on batch_first_flag."
            )

    @staticmethod
    def _validate_self_attention(
        config: object, name: str
    ) -> "DecoderSelfAttentionConfig":
        if not isinstance(
            config,
            (
                SelfAttentionConfig,
                SparseTopKAttentionConfig,
                SoftMixtureAttentionConfig,
                MixerAttentionConfig,
            ),
        ):
            raise TypeError(
                f"{name} must be a SelfAttentionConfig, "
                "SparseTopKAttentionConfig, SoftMixtureAttentionConfig, or MixerAttentionConfig, got "
                f"{type(config).__name__}."
            )
        if not isinstance(config, MixerAttentionConfig):
            validate_attention_geometry(config)
        return config

    @staticmethod
    def _validate_decoder_cross_attention_config(attention_config: object) -> None:
        if attention_config is None:
            return
        if (
            isinstance(attention_config, SparseTopKAttentionConfig)
            and attention_config.kv_has_expert_axis
        ):
            raise ValueError(
                "Decoder cross-attention requires shared key/value projections."
            )
        if not isinstance(
            attention_config,
            (IndependentAttentionConfig, SparseTopKAttentionConfig),
        ):
            raise TypeError(
                "cross_attention_config must be an IndependentAttentionConfig, "
                "SparseTopKAttentionConfig, or None; MixerAttentionConfig "
                "is self-processing only. Got "
                f"{type(attention_config).__name__}."
            )

        validate_attention_geometry(attention_config)

    @staticmethod
    def _validate_layer_norm_position(layer_norm_position: object) -> None:
        from emperor.layers import LayerNormPositionOptions

        if not isinstance(layer_norm_position, LayerNormPositionOptions):
            raise TypeError(
                "layer_norm_position must be a LayerNormPositionOptions value, "
                f"got {type(layer_norm_position).__name__}"
            )

    @staticmethod
    def _validate_residual_history_bridge(
        residual_config: object, *, owner_name: str
    ) -> None:
        from emperor.layers import AttentionResidualConfig

        if not isinstance(residual_config, AttentionResidualConfig):
            return
        raise ValueError(
            f"AttentionResidualConfig is not supported for {owner_name} until "
            "Transformer sublayers share an explicit forward-local history bridge."
        )

    @classmethod
    def _validate_consumers(
        cls,
        cfg: "TransformerDecoderLayerConfig | TransformerEncoderLayerConfig",
        width: int,
        attention: "DecoderSelfAttentionConfig",
        cross: IndependentAttentionConfig | SparseTopKAttentionConfig | None = None,
    ) -> GroupedConsumers:
        from emperor.transformer._feed_forward import (
            FeedForward,
            FeedForwardConfig,
            SwiGLUFeedForward,
            SwiGLUFeedForwardConfig,
        )

        owner = type(cfg).__name__
        feed_forward = cfg.feed_forward_config
        if not isinstance(feed_forward, (FeedForwardConfig, SwiGLUFeedForwardConfig)):
            raise TypeError(
                "feed_forward_config must be FeedForwardConfig or SwiGLUFeedForwardConfig."
            )

        # Layer supplies both widths to the child. Validate that same binding before
        # attention creates parameters, preserving omitted template dimensions.
        bound = replace(feed_forward, input_dim=width, output_dim=width)
        if isinstance(bound, FeedForwardConfig):
            validator = FeedForward.VALIDATOR
            uses_soft_moe = validator.uses_soft_moe(bound.stack_config)
            validator.validate_config(bound, uses_soft_moe=uses_soft_moe)
            if uses_soft_moe:
                if attention.batch_first_flag is None or (
                    cross is not None and cross.batch_first_flag is None
                ):
                    raise ValueError(
                        "Soft MoE requires explicit batch_first_flag on attention."
                    )
                # Slot routing owns its padding and expert grouping.
                feed_forward = None
        else:
            SwiGLUFeedForward.VALIDATOR.validate_config(bound)

        cls._validate_residual_history_bridge(cfg.residual_config, owner_name=owner)
        consumers = GroupedConsumers.resolve(
            (feed_forward, cfg.residual_config), root=owner
        )
        consumers.validate_token_scope(owner)
        return consumers

    @staticmethod
    def validate_grouped_consumers(
        model: "TransformerEncoderLayer | TransformerDecoderLayer",
        hidden: Tensor,
        padding_mask: Tensor | None,
        attention_mask: Tensor | None,
        *,
        cross_model: Module | None = None,
        cross_attention_mask: Tensor | None = None,
        encoder_output: Tensor | None = None,
        encoder_padding_mask: Tensor | None = None,
    ) -> None:
        explicit_mask = attention_mask is not None or (
            cross_model is not None and cross_attention_mask is not None
        )
        if model.feed_forward_layer.uses_soft_moe and explicit_mask:
            raise ValueError(
                "Soft MoE does not support explicit pairwise attention masks."
            )
        grouping = model.grouping
        if not grouping.enabled:
            return

        # Malformed masks must fail at the attention that owns them, before
        # grouping checks report an otherwise valid but ineligible mask.
        attention = cast("_AttentionInputs", model.self_attention_model)
        if padding_mask is not None or attention_mask is not None:
            attention.validate_attention_masks(
                hidden, hidden, padding_mask, attention_mask
            )
        if (
            cross_model is not None
            and encoder_output is not None
            and (encoder_padding_mask is not None or cross_attention_mask is not None)
        ):
            cross = cast("_AttentionInputs", cross_model)
            cross.validate_attention_masks(
                hidden, encoder_output, encoder_padding_mask, cross_attention_mask
            )
        batch_first = _batch_first(hidden, attention.batch_first_flag)
        grouping.validate_sequence(hidden, batch_first=batch_first)
        grouping.validate_padding(padding_mask)
        if explicit_mask or model.feed_forward_layer.causal_prefix_flag:
            raise ValueError(
                "Adaptive grouping context sharing is restricted after causal or explicitly masked attention."
            )

    @classmethod
    def validate_encoder_layer_forward_inputs(
        cls,
        model: "TransformerEncoderLayer",
        source_token_embeddings: "Tensor",
        source_key_padding_mask: "Tensor | None" = None,
    ) -> None:
        cls._validate_last_dim(
            source_token_embeddings, model.embedding_dim, "source_token_embeddings"
        )
        cls._validate_transformer_key_padding_mask_shape(
            source_token_embeddings,
            source_key_padding_mask,
            model.feed_forward_layer.batch_first,
        )

    @classmethod
    def validate_decoder_layer_forward_inputs(
        cls,
        model: "TransformerDecoderLayer",
        target_token_embeddings: "Tensor",
        encoder_output: "Tensor | None",
        target_key_padding_mask: "Tensor | None" = None,
    ) -> None:
        cls._validate_last_dim(
            target_token_embeddings, model.embedding_dim, "target_token_embeddings"
        )
        cls._validate_transformer_key_padding_mask_shape(
            target_token_embeddings,
            target_key_padding_mask,
            model.feed_forward_layer.batch_first,
        )
        if model.cross_attention_model is None:
            return
        if encoder_output is None:
            raise ValueError(
                "TransformerDecoderLayer with cross-attention requires "
                "encoder_output, received None."
            )
        if target_token_embeddings.ndim == 3:
            cls._validate_decoder_layouts(
                _batch_first(
                    target_token_embeddings, model.feed_forward_layer.batch_first
                ),
                _batch_first(
                    target_token_embeddings,
                    cast(
                        "_AttentionInputs", model.cross_attention_model
                    ).batch_first_flag,
                ),
            )
        cls._validate_last_dim(encoder_output, model.embedding_dim, "encoder_output")

    @staticmethod
    def validate_transformer_forward_inputs(
        model: "Transformer",
        source_token_embeddings: "Tensor | None",
        target_token_embeddings: "Tensor | None",
    ) -> None:
        if model.encoder_model is not None and source_token_embeddings is None:
            raise ValueError(
                "Transformer with an encoder requires source_token_embeddings, "
                "received None."
            )
        if model.decoder_model is not None and target_token_embeddings is None:
            raise ValueError(
                "Transformer with a decoder requires target_token_embeddings, "
                "received None."
            )

    @staticmethod
    def _validate_last_dim(
        tensor: "Tensor | None",
        expected_dim: int,
        name: str,
    ) -> None:
        if tensor is None:
            raise ValueError(f"{name} is required, received None.")
        if tensor.size(-1) != expected_dim:
            raise ValueError(
                f"{name} last dimension must be {expected_dim}, received "
                f"{tensor.size(-1)}."
            )

    @staticmethod
    def _validate_transformer_key_padding_mask_shape(
        hidden: "Tensor",
        key_padding_mask: "Tensor | None",
        batch_first: bool | None,
    ) -> None:
        if key_padding_mask is None:
            return
        if hidden.dim() != 3:
            expected_shape = (hidden.size(0),)
        else:
            batch_first_flag = _batch_first(hidden, batch_first)
            batch_axis = 0 if batch_first_flag else 1
            sequence_axis = 1 if batch_first_flag else 0
            expected_shape = (
                hidden.size(batch_axis),
                hidden.size(sequence_axis),
            )
        if tuple(key_padding_mask.shape) != expected_shape:
            raise RuntimeError(
                f"key_padding_mask must have shape {expected_shape}, got "
                f"{tuple(key_padding_mask.shape)}."
            )
