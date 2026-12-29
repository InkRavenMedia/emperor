from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from emperor._validation import AdaptiveGroupingTraversal, ConfigurationVisit
from emperor.layers import Layer, LayerStack
from emperor.transformer.sequence_expansion._validation.state import (
    ExpansionStateValidator,
)

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.layers import LayerConfig, LayerStackConfig
    from emperor.nn import Module
    from emperor.transformer._config import (
        TransformerDecoderLayerConfig,
        TransformerEncoderLayerConfig,
    )
    from emperor.transformer.sequence_expansion import SequenceExpansionConfig


class TransformerExpansionBlockValidator(Layer.VALIDATOR, ExpansionStateValidator):
    STACK_VALIDATOR = LayerStack.VALIDATOR
    OPTIONAL_FIELDS = Layer.VALIDATOR.OPTIONAL_FIELDS | {"sequence_expansion_config"}

    @classmethod
    def validate_config_family(
        cls, cfg: LayerConfig, overrides: LayerConfig | None
    ) -> None:
        from emperor.transformer import Transformer
        from emperor.transformer._config import (
            TransformerDecoderBlockLayerConfig,
            TransformerEncoderBlockLayerConfig,
        )

        expected = (
            TransformerDecoderBlockLayerConfig
            if cls.DECODER
            else TransformerEncoderBlockLayerConfig
        )
        Transformer.VALIDATOR.validate_config_family(cfg, overrides, expected)

    @classmethod
    def validate(cls, model: Layer) -> None:
        super().validate(model)
        block_config = model.cfg
        expansion_config = getattr(block_config, "sequence_expansion_config", None)
        if expansion_config is None:
            return

        from emperor.transformer.sequence_expansion._config import (
            SequenceExpansionConfig,
        )
        from emperor.transformer.sequence_expansion._model import SequenceExpansion

        if not isinstance(expansion_config, SequenceExpansionConfig):
            raise TypeError(
                "sequence_expansion_config must be SequenceExpansionConfig or None."
            )

        effective_expansion = replace(
            expansion_config, embedding_dim=block_config.input_dim
        )
        SequenceExpansion.VALIDATOR.validate_config(effective_expansion)
        if effective_expansion.policy is not None:
            from emperor.transformer.sequence_expansion import ExpansionOwner

            if effective_expansion.policy.owner is ExpansionOwner.DISABLED:
                return
            if (
                effective_expansion.policy.owner is not ExpansionOwner.LAYER
                or effective_expansion.policy.first != 1
            ):
                raise ValueError(
                    "A standalone transformer block requires LAYER ownership at event 1."
                )
        transformer = block_config.layer_model_config
        cls.validate_transformer_layer(block_config, transformer)
        transformer = cast(
            "TransformerDecoderLayerConfig | TransformerEncoderLayerConfig", transformer
        )
        cls.validate_expansion_components(transformer)
        cls._validate_token_stream(block_config)
        cls._validate_additive_residual(transformer.residual_config)

    @classmethod
    def validate_scheduled_stack(
        cls, stack: LayerStackConfig, expansion: SequenceExpansionConfig
    ) -> None:
        from emperor.transformer.sequence_expansion import (
            ExpansionOwner,
            SequenceExpansion,
        )

        SequenceExpansion.VALIDATOR.validate_template(expansion)
        assert (
            expansion.policy is not None
            and stack.layer_config is not None
            and stack.num_layers is not None
        )
        if expansion.policy.owner is ExpansionOwner.DISABLED:
            return
        if expansion.policy.owner is not ExpansionOwner.LAYER:
            raise ValueError(
                "Expansion requires the selected recurrent or neuron owner above this stack."
            )
        if stack.input_dim != stack.output_dim or (
            stack.num_layers > 1 and stack.input_dim != stack.hidden_dim
        ):
            raise ValueError("Scheduled expansion requires a constant stack width.")
        if expansion.policy.first > stack.num_layers:
            raise ValueError("No eligible layer in the expansion schedule.")
        cls.validate_expansion_components(
            cast(
                "TransformerEncoderLayerConfig | TransformerDecoderLayerConfig",
                stack.layer_config.layer_model_config,
            )
        )
        for controller in ("halting_config", "memory_config", "gate_config"):
            if (
                getattr(stack.layer_config, controller) is not None
                or getattr(stack, "shared_" + controller) is not None
            ):
                raise ValueError(
                    f"Scheduled expansion cannot resize layer {controller}."
                )

    @classmethod
    def validate_expansion_components(
        cls, transformer: TransformerDecoderLayerConfig | TransformerEncoderLayerConfig
    ) -> None:
        from emperor.transformer._config import TransformerDecoderLayerConfig

        if isinstance(transformer, TransformerDecoderLayerConfig):
            attention = transformer.self_attention_config
            cross_attention = transformer.cross_attention_config
        else:
            attention = transformer.attention_config
            cross_attention = None
        cls._validate_self_attention(attention)
        cls._validate_feed_forward(transformer.feed_forward_config)
        cls._validate_cross_attention(cross_attention)

    @classmethod
    def validate_transformer_layer(
        cls, block_config: LayerConfig, transformer: object
    ) -> None:
        from emperor.transformer._config import (
            TransformerDecoderLayerConfig,
            TransformerEncoderLayerConfig,
        )

        config_type = (
            TransformerDecoderLayerConfig
            if cls.DECODER
            else TransformerEncoderLayerConfig
        )
        if not isinstance(transformer, config_type):
            raise ValueError(f"SequenceExpansion requires {config_type.__name__}.")
        if (
            block_config.input_dim != block_config.output_dim
            or block_config.input_dim != transformer.embedding_dim
        ):
            raise ValueError(
                "SequenceExpansion requires a consistent transformer embedding dimension."
            )

    @classmethod
    def _validate_self_attention(cls, attention_config: object) -> None:
        from emperor.attention import (
            MixerAttentionConfig,
            SelfAttentionConfig,
            SoftMixtureAttentionConfig,
            SparseTopKAttentionConfig,
        )

        if isinstance(attention_config, MixerAttentionConfig):
            if cls.DECODER or not attention_config.batch_first_flag:
                raise ValueError(
                    "SequenceExpansion requires batch-first MixerAttention in an encoder."
                )
            return

        if (
            not isinstance(
                attention_config,
                (
                    SelfAttentionConfig,
                    SparseTopKAttentionConfig,
                    SoftMixtureAttentionConfig,
                ),
            )
            or attention_config.batch_first_flag is not True
            or (not cls.DECODER and attention_config.causal_attention_mask_flag)
        ):
            raise ValueError(
                "SequenceExpansion requires batch-first SelfAttentionConfig, SparseTopKAttentionConfig or SoftMixtureAttentionConfig (noncausal for encoders)."
            )
        if (
            attention_config.relative_positional_embedding_config is not None
            or getattr(attention_config, "rotary_base", None) is not None
        ):
            raise ValueError(
                "SequenceExpansion does not yet support relative or rotary attention positions."
            )

    @staticmethod
    def _validate_feed_forward(feed_forward_config: object) -> None:
        from emperor.transformer._feed_forward.config import (
            FeedForwardConfig,
            SwiGLUFeedForwardConfig,
        )

        if not isinstance(
            feed_forward_config, (FeedForwardConfig, SwiGLUFeedForwardConfig)
        ):
            raise ValueError(
                "SequenceExpansion requires a pointwise feed-forward module."
            )

    @staticmethod
    def _validate_cross_attention(cross_attention_config: object) -> None:
        if cross_attention_config is None:
            return
        from emperor.attention import (
            IndependentAttentionConfig,
            SparseTopKAttentionConfig,
        )

        if (
            not isinstance(
                cross_attention_config,
                (IndependentAttentionConfig, SparseTopKAttentionConfig),
            )
            or cross_attention_config.batch_first_flag is not True
            or (
                isinstance(cross_attention_config, SparseTopKAttentionConfig)
                and cross_attention_config.kv_has_expert_axis
            )
        ):
            raise ValueError(
                "SequenceExpansion requires batch-first IndependentAttentionConfig or SparseTopKAttentionConfig with shared key/value projections for cross-attention."
            )
        if (
            cross_attention_config.relative_positional_embedding_config is not None
            or getattr(cross_attention_config, "rotary_base", None) is not None
        ):
            raise ValueError(
                "SequenceExpansion does not yet support relative or rotary cross-attention positions."
            )

    @classmethod
    def _validate_token_stream(cls, block_config: LayerConfig) -> None:
        token_block_config = replace(block_config, sequence_expansion_config=None)
        grouping_path = AdaptiveGroupingTraversal(
            token_block_config, root=type(block_config).__name__
        ).first_path()
        if grouping_path is not None:
            raise ValueError(
                f"SequenceExpansion does not support adaptive parameter grouping at {grouping_path}."
            )
        for visit in ConfigurationVisit.walk(
            token_block_config, type(block_config).__name__
        ):
            cls._validate_token_component(visit.config, token_block_config, visit.path)

    @classmethod
    def _validate_token_component(
        cls, config: ConfigBase, token_block_config: LayerConfig, path: str
    ) -> None:
        from emperor.experts import (
            MixtureOfExpertsConfig,
            MixtureOfExpertsLayerConfig,
            MixtureOfExpertsModelConfig,
        )
        from emperor.layers import LayerConfig, RecurrentCompositionConfig
        from emperor.linears import LinearLayerConfig
        from emperor.transformer._feed_forward.config import FeedForwardConfig

        if isinstance(config, RecurrentCompositionConfig):
            raise ValueError(
                "SequenceExpansion does not support recurrent attention/feed-forward components."
            )
        if isinstance(config, LayerConfig):
            cls._validate_layer_composition(config, path)
        if isinstance(config, FeedForwardConfig):
            from emperor.layers import LayerStackConfig

            if not isinstance(
                config.stack_config, (LayerStackConfig, MixtureOfExpertsModelConfig)
            ):
                raise ValueError(
                    "SequenceExpansion requires a pointwise feed-forward stack or mixture of experts."
                )
        if isinstance(config, LayerConfig) and config is not token_block_config:
            allowed_model_types = (
                (LinearLayerConfig, MixtureOfExpertsConfig)
                if isinstance(config, MixtureOfExpertsLayerConfig)
                else (LinearLayerConfig,)
            )
            if config.layer_model_config is not None and not isinstance(
                config.layer_model_config, allowed_model_types
            ):
                raise ValueError(
                    "SequenceExpansion requires linear, adaptive linear, or expert projection/feed-forward stacks."
                )
        for name in (
            "shared_halting_config",
            "shared_memory_config",
            "shared_gate_config",
        ):
            if getattr(config, name, None) is not None:
                raise ValueError(
                    f"SequenceExpansion does not support {name} at {path}."
                )

    @classmethod
    def _validate_layer_composition(cls, config: LayerConfig, path: str) -> None:
        for name in ("halting_config", "memory_config", "gate_config"):
            if getattr(config, name) is not None:
                raise ValueError(
                    f"SequenceExpansion does not support {name} at {path}."
                )
        cls._validate_additive_residual(config.residual_config)

    @staticmethod
    def _validate_additive_residual(residual: object) -> None:
        from emperor.layers import AdditiveResidualConfig

        if residual is not None and type(residual) is not AdditiveResidualConfig:
            raise ValueError(
                "SequenceExpansion supports additive residual connections only."
            )

    @classmethod
    def validate_shared_gate(cls, expansion: object, model: Module) -> None:
        cls.validate_shared_controller(expansion, "gates")
        cls.STACK_VALIDATOR.validate_shared_gate_model(model)

    @staticmethod
    def validate_shared_controller(expansion: object, controller: str) -> None:
        if expansion is not None:
            raise ValueError(f"SequenceExpansion does not support shared {controller}.")


class TransformerEncoderBlockValidator(TransformerExpansionBlockValidator):
    pass


class TransformerDecoderBlockValidator(TransformerExpansionBlockValidator):
    DECODER = True
