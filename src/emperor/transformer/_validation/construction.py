"""Validation at the Transformer and individual layer entry points."""

from typing import TYPE_CHECKING, cast

from emperor.attention import (
    IndependentAttentionConfig,
    MixerAttentionConfig,
    SelfAttentionConfig,
    SoftMixtureAttentionConfig,
    SparseTopKAttentionConfig,
)
from emperor.config import ConfigBase
from emperor.transformer._config import TransformerEncoderLayerConfig
from emperor.transformer._feed_forward.validation import FeedForwardValidator
from emperor.transformer._grouping import GroupedConsumers
from emperor.transformer._topology import (
    TransformerLayout,
    TransformerTopologyValidator,
)
from emperor.transformer._validation.inputs import TransformerInputValidator

if TYPE_CHECKING:
    from emperor.transformer._config import (
        DecoderSelfAttentionConfig,
        TransformerDecoderLayerConfig,
    )
    from emperor.transformer._layers.decoder import TransformerDecoderLayer
    from emperor.transformer._layers.encoder import TransformerEncoderLayer
    from emperor.transformer._model import Transformer


class TransformerValidator(TransformerTopologyValidator, TransformerInputValidator):
    """Check all layer templates before constructing either stack."""

    FEED_FORWARD_VALIDATOR = FeedForwardValidator
    OPTIONAL_FIELDS = {
        "cross_attention_config",
        "residual_config",
        "normalization",
    }

    @staticmethod
    def validate_config_family(
        cfg: object, overrides: object, expected: type[ConfigBase]
    ) -> None:
        if not isinstance(cfg, expected):
            raise TypeError(f"cfg must be {expected.__name__}")
        if overrides is not None and not isinstance(overrides, expected):
            raise TypeError(f"overrides must be {expected.__name__} or None")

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

    @classmethod
    def _validate_self_attention(
        cls, config: object, name: str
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
            cls.validate_attention_geometry(config)
        return config

    @classmethod
    def _validate_decoder_cross_attention_config(cls, attention_config: object) -> None:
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

        cls.validate_attention_geometry(attention_config)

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
        owner = type(cfg).__name__
        feed_forward = cfg.feed_forward_config
        uses_soft_moe = cls.FEED_FORWARD_VALIDATOR.validate_layer_template(
            feed_forward, embedding_dim=width
        )
        if uses_soft_moe:
            if attention.batch_first_flag is None or (
                cross is not None and cross.batch_first_flag is None
            ):
                raise ValueError(
                    "Soft MoE requires explicit batch_first_flag on attention."
                )
            # Slot routing owns its padding and expert grouping.
            feed_forward = None

        cls._validate_residual_history_bridge(cfg.residual_config, owner_name=owner)
        consumers = GroupedConsumers.resolve(
            (feed_forward, cfg.residual_config), root=owner
        )
        consumers.validate_token_scope(owner)
        return consumers
