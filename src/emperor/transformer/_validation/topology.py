from typing import TYPE_CHECKING, Protocol, cast

from emperor._validation import AdaptiveGroupingTraversal, ValidatorBase
from emperor.attention import (
    AttentionVariants,
    MultiHeadAttentionConfig,
    SelfAttentionConfig,
    SparseTopKAttentionConfig,
)
from emperor.layers import (
    LayerConfig,
    LayerStackConfig,
    NormalizationOptions,
    RecurrentCompositionConfig,
)
from emperor.transformer._config import (
    TransformerDecoderBlockLayerConfig,
    TransformerEncoderBlockLayerConfig,
)
from emperor.transformer._topology import StackConfig

if TYPE_CHECKING:
    from emperor.experts import SparseTopKMixtureOfExpertsConfig
    from emperor.transformer._model import Transformer

    class _AttentionChecks(Protocol):
        def validate_config(
            self, config: AttentionVariants.SelfProcessing | AttentionVariants.Cross
        ) -> None: ...
        def resolve_grouped_projection_roots(
            self, config: MultiHeadAttentionConfig
        ) -> tuple[tuple[str, object], ...]: ...
        def validate_routing_descendants(
            self, experts: SparseTopKMixtureOfExpertsConfig, *, causal: bool
        ) -> None: ...
        def validate_head_divisibility(
            self, config: MultiHeadAttentionConfig
        ) -> None: ...
        def validate_rotary_config(
            self, config: SelfAttentionConfig, head_dim: int
        ) -> None: ...

    class _AttentionOwner(Protocol):
        VALIDATOR: _AttentionChecks


class TransformerTopologyValidator(ValidatorBase):
    @classmethod
    def validate_transformer(cls, model: "Transformer") -> None:
        cls._validate_normalization(getattr(model.cfg, "final_normalization", None))
        encoder = model.cfg.encoder_stack_config
        decoder = model.cfg.decoder_stack_config
        if encoder is None and decoder is None:
            raise ValueError(
                "TransformerConfig requires at least one of "
                "encoder_stack_config or decoder_stack_config to be set; "
                "both are None."
            )
        cls._validate_stack_config_types(encoder, decoder)

    @staticmethod
    def _validate_normalization(normalization: object) -> None:
        if normalization is not None and not isinstance(
            normalization, NormalizationOptions
        ):
            raise TypeError(
                "final_normalization must be a NormalizationOptions value or None"
            )

    @staticmethod
    def _validate_stack_config_types(*stacks: object) -> None:
        for stack in stacks:
            if stack is not None and not isinstance(stack, StackConfig):
                raise TypeError(
                    "Transformer stack configurations must be LayerStackConfig or "
                    f"RecurrentCompositionConfig, got {type(stack).__name__}."
                )

    @staticmethod
    def validate_attention_template(
        config: AttentionVariants.SelfProcessing | AttentionVariants.Cross,
    ) -> None:
        cast("_AttentionOwner", config.registry_owner()).VALIDATOR.validate_config(
            config
        )

    @staticmethod
    def validate_attention_geometry(
        attention: MultiHeadAttentionConfig,
        *,
        cross: bool = False,
        causal_queries: bool = False,
    ) -> None:
        validator = cast("_AttentionOwner", attention.registry_owner()).VALIDATOR
        validator.validate_head_divisibility(attention)
        if cross:
            if (
                causal_queries
                and isinstance(attention, SparseTopKAttentionConfig)
                and attention.experts_config is not None
            ):
                validator.validate_routing_descendants(
                    attention.experts_config, causal=True
                )
            grouped = validator.resolve_grouped_projection_roots(attention)
            if grouped:
                raise ValueError(
                    f"Decoder cross-attention cannot share adaptive grouping context at {grouped[0][0]}."
                )
        if isinstance(attention, SelfAttentionConfig):
            assert (
                attention.embedding_dim is not None and attention.num_heads is not None
            )
            validator.validate_rotary_config(
                attention,
                (attention.query_key_projection_dim or attention.embedding_dim)
                // attention.num_heads,
            )

    @staticmethod
    def validate_stack_entry(location: str, config: object) -> None:
        if isinstance(
            config,
            (
                TransformerEncoderBlockLayerConfig,
                TransformerDecoderBlockLayerConfig,
            ),
        ):
            from emperor.transformer.sequence_expansion import SequenceExpansion

            if config.sequence_expansion_config is not None:
                SequenceExpansion.VALIDATOR.validate_template(
                    config.sequence_expansion_config
                )
        if isinstance(config, LayerStackConfig):
            gate = config.shared_gate_config
            gate_path = f"{location}.shared_gate_config"
        elif isinstance(config, (RecurrentCompositionConfig, LayerConfig)):
            gate = config.gate_config
            gate_path = f"{location}.gate_config"
        else:
            return
        grouping_path = AdaptiveGroupingTraversal(gate, root=gate_path).first_path()
        if grouping_path is not None:
            raise ValueError(
                "Enabled adaptive parameter grouping is not supported in an "
                "outer Transformer gate because that gate receives rank-three "
                f"token tensors. Found grouping at {grouping_path}."
            )

    @staticmethod
    def validate_decoder_cross_attention_has_encoder(
        encoder_stack_config: StackConfig | None, cross_attention: bool
    ) -> None:
        if encoder_stack_config is None and cross_attention:
            raise ValueError(
                "A decoder-only Transformer (no encoder_stack_config) must "
                "configure the decoder layer with cross_attention_config=None; "
                "cross-attention requires encoder output."
            )

    @staticmethod
    def validate_connected_axes(
        source_axes: set[bool | None], target_axes: set[bool | None]
    ) -> None:
        for axes in (source_axes, target_axes):
            if True in axes and False in axes:
                raise ValueError(
                    "Connected Transformer attention layers must agree on batch_first_flag."
                )
