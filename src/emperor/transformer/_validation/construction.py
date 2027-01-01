from typing import TYPE_CHECKING, cast

from emperor._validation import AdaptiveGroupingTraversal, ConfigurationVisit
from emperor.attention import (
    LinearAttentionConfig,
    MultiHeadAttentionConfig,
    SelfAttentionConfig,
    SelfAttentionProjectionStrategy,
    SparseTopKAttentionConfig,
    SynthesizerAttentionConfig,
)
from emperor.config import ConfigBase
from emperor.transformer._config import (
    DecoderCrossAttentionConfig,
    DecoderSelfAttentionConfig,
    DisabledSelfAttentionConfig,
    TransformerEncoderLayerConfig,
)
from emperor.transformer._feed_forward.validation import FeedForwardValidator
from emperor.transformer._topology import TransformerLayout
from emperor.transformer._validation.inputs import TransformerInputValidator
from emperor.transformer._validation.topology import TransformerTopologyValidator

if TYPE_CHECKING:
    from emperor.transformer._config import TransformerDecoderLayerConfig


class TransformerValidator(TransformerTopologyValidator, TransformerInputValidator):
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
    def validate_layer_template(
        cls,
        cfg: "TransformerDecoderLayerConfig | TransformerEncoderLayerConfig",
    ) -> None:
        width = cast(int, cfg.embedding_dim)
        cls._validate_layer_config(cfg, width)
        if isinstance(cfg, TransformerEncoderLayerConfig):
            cls._validate_self_attention(
                cfg.attention_config, "attention_config", width
            )
            return

        cls._validate_self_attention(
            cfg.self_attention_config, "self_attention_config", width
        )
        cross = cfg.cross_attention_config
        cls.validate_cross_attention_config(
            cross,
            causal_queries=bool(
                getattr(cfg.self_attention_config, "causal_attention_mask_flag", False)
            ),
        )
        if cross is not None:
            attention = cast("DecoderSelfAttentionConfig", cfg.self_attention_config)
            cls._validate_decoder_layouts(
                attention.batch_first_flag, cross.batch_first_flag
            )
            if cross.embedding_dim != width:
                raise ValueError(
                    "cross_attention_config.embedding_dim must match the Transformer embedding_dim."
                )
            cls.validate_attention_template(cross)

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
    def _validate_self_attention(cls, config: object, name: str, width: int) -> None:
        if not isinstance(config, DecoderSelfAttentionConfig):
            raise TypeError(
                f"{name} must be a supported self-attention or token mixer configuration, got "
                f"{type(config).__name__}."
            )
        if isinstance(config, DisabledSelfAttentionConfig):
            cls.validate_required_fields(config)
            cls.validate_field_types(config)
            return
        cls.validate_aligned_positions(config)
        if config.embedding_dim != width:
            raise ValueError(
                f"{name}.embedding_dim must match the Transformer embedding_dim."
            )
        if isinstance(config, MultiHeadAttentionConfig):
            cls.validate_attention_geometry(config)

    @staticmethod
    def validate_aligned_positions(config: DecoderSelfAttentionConfig) -> None:
        if isinstance(
            config, SynthesizerAttentionConfig
        ) and config.query_offset not in (None, 0):
            raise ValueError(
                "Transformer self-attention requires query_offset=0 because query and source positions are aligned."
            )

    @classmethod
    def validate_cross_attention_config(
        cls, attention_config: object, *, causal_queries: bool = False
    ) -> None:
        if attention_config is None:
            return
        if (
            isinstance(attention_config, SparseTopKAttentionConfig)
            and attention_config.kv_has_expert_axis
        ):
            raise ValueError(
                "Decoder cross-attention requires shared key/value projections."
            )
        if not isinstance(attention_config, DecoderCrossAttentionConfig):
            raise TypeError(
                "cross_attention_config must support distinct query and source tensors. "
                "MixerAttentionConfig is self-processing only. Got "
                f"{type(attention_config).__name__}."
            )
        if isinstance(attention_config, SelfAttentionConfig) and (
            attention_config.projection_strategy
            is SelfAttentionProjectionStrategy.FUSED
            or attention_config.rotary_base is not None
            or attention_config.window_radius is not None
            or attention_config.source_memory_flag
        ):
            raise ValueError(
                "Decoder cross-attention requires independent query and context projections "
                "without rotary positions, local windows or self memory."
            )
        if (
            isinstance(attention_config, LinearAttentionConfig)
            and attention_config.causal_attention_mask_flag
        ):
            raise ValueError(
                "Kernel cross-attention requires a fixed noncausal source."
            )
        cls.validate_attention_geometry(
            attention_config, cross=True, causal_queries=causal_queries
        )

    @staticmethod
    def validate_window_consumers(
        cfg: "TransformerDecoderLayerConfig | TransformerEncoderLayerConfig",
        *,
        grouped: bool,
        uses_soft_moe: bool,
    ) -> None:
        attention = (
            cfg.attention_config
            if isinstance(cfg, TransformerEncoderLayerConfig)
            else cfg.self_attention_config
        )
        if (
            isinstance(attention, SelfAttentionConfig)
            and attention.window_radius is not None
            and (grouped or uses_soft_moe)
        ):
            raise ValueError(
                "A local attention window cannot be combined with grouped consumers or a token-sharing Soft MoE feed-forward layer."
            )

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
    def validate_consumer_compatibility(
        cls,
        cfg: "TransformerDecoderLayerConfig | TransformerEncoderLayerConfig",
        uses_soft_moe: bool,
    ) -> None:
        if isinstance(cfg, TransformerEncoderLayerConfig):
            attention = cfg.attention_config
            cross = None
        else:
            attention = cfg.self_attention_config
            cross = cfg.cross_attention_config
        assert attention is not None
        if uses_soft_moe and (
            attention.batch_first_flag is None
            or (cross is not None and cross.batch_first_flag is None)
        ):
            raise ValueError(
                "Soft MoE requires explicit batch_first_flag on attention."
            )
        if isinstance(
            attention, DisabledSelfAttentionConfig
        ) and TransformerLayout.requires_causal_prefix(cfg):
            cls.validate_causal_consumers(cfg)

        cls._validate_residual_history_bridge(
            cfg.residual_config, owner_name=type(cfg).__name__
        )

    @staticmethod
    def validate_causal_consumers(
        cfg: "TransformerDecoderLayerConfig | TransformerEncoderLayerConfig",
    ) -> None:
        from emperor.experts import SparseTopKMixtureOfExpertsConfig
        from emperor.sampler import SamplerConfig

        for name in ("feed_forward_config", "residual_config"):
            child = getattr(cfg, name)
            grouping = AdaptiveGroupingTraversal(child, root=name).first_path()
            if grouping is not None:
                raise ValueError(
                    f"Causal prefixes cannot share adaptive grouping context at {grouping}."
                )
            for visit in ConfigurationVisit.walk(child, name):
                config = visit.config
                if isinstance(config, SamplerConfig) and config.couples_rows:
                    raise ValueError(
                        f"Causal prefixes require independent token routing at {visit.path}."
                    )
                if (
                    isinstance(config, SparseTopKMixtureOfExpertsConfig)
                    and config.capacity_factor
                ):
                    raise ValueError(
                        f"Causal prefixes require independent token routing with capacity_factor=0 at {visit.path}."
                    )
