"""Check supported Transformer block composition and mask resizing before expansion."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from emperor._validation import _configuration_visits, _first_adaptive_grouping_path
from emperor.layers import Layer

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.config import ConfigBase
    from emperor.layers import LayerConfig, LayerState
    from emperor.transformer._config import (
        TransformerDecoderLayerConfig,
        TransformerEncoderLayerConfig,
    )
    from emperor.transformer._state import TransformerDecoderLayerState


class TransformerExpansionBlockValidator(Layer.VALIDATOR):
    OPTIONAL_FIELDS = Layer.VALIDATOR.OPTIONAL_FIELDS | {"sequence_expansion_config"}
    DECODER = False

    @classmethod
    def validate_config_family(
        cls, cfg: LayerConfig, overrides: LayerConfig | None
    ) -> None:
        from emperor.transformer._config import (
            TransformerDecoderBlockLayerConfig,
            TransformerEncoderBlockLayerConfig,
        )
        from emperor.transformer._validation import validate_config_family

        expected = (
            TransformerDecoderBlockLayerConfig
            if cls.DECODER
            else TransformerEncoderBlockLayerConfig
        )
        validate_config_family(cfg, overrides, expected)

    @classmethod
    def validate(cls, model: Layer) -> None:
        super().validate(model)
        block_config = model.cfg
        expansion_config = getattr(block_config, "sequence_expansion_config", None)
        if expansion_config is None:
            return

        from emperor.transformer._config import TransformerDecoderLayerConfig
        from emperor.transformer.sequence_expansion._config import (
            SequenceExpansionConfig,
        )
        from emperor.transformer.sequence_expansion._model import SequenceExpansion

        if not isinstance(expansion_config, SequenceExpansionConfig):
            raise TypeError(
                "sequence_expansion_config must be SequenceExpansionConfig or None."
            )

        # The block supplies the effective width even when the child is a template.
        effective_expansion = replace(
            expansion_config, embedding_dim=block_config.input_dim
        )
        SequenceExpansion.VALIDATOR.validate_config(effective_expansion)
        transformer = cls._transformer_layer(block_config)
        if isinstance(transformer, TransformerDecoderLayerConfig):
            attention = transformer.self_attention_config
            cross_attention = transformer.cross_attention_config
        else:
            attention = transformer.attention_config
            cross_attention = None
        cls._validate_self_attention(attention)
        cls._validate_feed_forward(transformer.feed_forward_config)
        cls._validate_cross_attention(cross_attention)
        cls._validate_token_stream(block_config)
        cls._validate_additive_residual(transformer.residual_config)

    @classmethod
    def _transformer_layer(
        cls, block_config: LayerConfig
    ) -> TransformerDecoderLayerConfig | TransformerEncoderLayerConfig:
        from emperor.transformer._config import (
            TransformerDecoderLayerConfig,
            TransformerEncoderLayerConfig,
        )

        transformer = block_config.layer_model_config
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
        return transformer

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
        from emperor.transformer._feed_forward import (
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
        # These constraints protect the expanding token stream. The predictor
        # consumes one pooled vector per sample and owns its own model validation.
        token_block_config = replace(block_config, sequence_expansion_config=None)
        grouping_path = _first_adaptive_grouping_path(
            token_block_config, root=type(block_config).__name__
        )
        if grouping_path is not None:
            raise ValueError(
                f"SequenceExpansion does not support adaptive parameter grouping at {grouping_path}."
            )
        for visit in _configuration_visits(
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
        from emperor.transformer._feed_forward import FeedForwardConfig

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
    def validate_expansion_state(cls, state: LayerState) -> None:
        from emperor.transformer._state import (
            TransformerDecoderLayerState,
            TransformerEncoderLayerState,
        )

        state_type = (
            TransformerDecoderLayerState
            if cls.DECODER
            else TransformerEncoderLayerState
        )
        if not isinstance(state, state_type):
            raise TypeError(
                f"SequenceExpansion requires {state_type.__name__} to preserve expansion records."
            )
        if isinstance(state, TransformerDecoderLayerState):
            cls._validate_decoder_masks(state)
        elif state.attention_mask is not None:
            raise ValueError(
                "SequenceExpansion supports padding masks only, not pairwise attention masks."
            )
        if state.halting_state is not None or state.residual_state is not None:
            raise ValueError(
                "SequenceExpansion cannot resize existing halting or residual history state."
            )

    @classmethod
    def _validate_decoder_masks(cls, state: TransformerDecoderLayerState) -> None:
        target_sequence_length = cls._target_length(state.hidden)
        cls._validate_target_attention_mask(
            state.target_attention_mask, target_sequence_length, state.hidden.dtype
        )
        cls._validate_cross_attention_mask(
            state.cross_attention_mask, target_sequence_length, state.encoder_output
        )

    @staticmethod
    def _target_length(hidden: object) -> int:
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
            raise ValueError(
                "SequenceExpansion requires floating [batch, sequence, embedding_dim] input."
            )
        return hidden.size(1)

    @staticmethod
    def _validate_target_attention_mask(
        target_mask: object, target_sequence_length: int, dtype: torch.dtype
    ) -> None:
        if target_mask is None:
            return

        if (
            not isinstance(target_mask, torch.Tensor)
            or target_mask.ndim not in (2, 3)
            or target_mask.shape[-2:]
            != (target_sequence_length, target_sequence_length)
        ):
            raise ValueError(
                "SequenceExpansion target_attention_mask must match the current target length."
            )
        causal_mask = torch.ones(
            target_sequence_length,
            target_sequence_length,
            device=target_mask.device,
            dtype=torch.bool,
        ).triu(1)
        expected_causal_mask = (
            causal_mask
            if target_mask.dtype == torch.bool
            else torch.zeros_like(causal_mask, dtype=dtype).masked_fill(
                causal_mask, -torch.inf
            )
        )
        if (
            target_mask.dtype != torch.bool and not target_mask.is_floating_point()
        ) or not torch.equal(target_mask, expected_causal_mask.expand_as(target_mask)):
            raise ValueError(
                "SequenceExpansion can resize only standard causal target_attention_mask values; use None for configured attention masking."
            )

    @staticmethod
    def _validate_cross_attention_mask(
        cross_mask: object, target_sequence_length: int, encoder_output: Tensor | None
    ) -> None:
        if cross_mask is None or encoder_output is None:
            return

        if (
            not isinstance(cross_mask, torch.Tensor)
            or cross_mask.ndim not in (2, 3)
            or cross_mask.shape[-2:] != (target_sequence_length, encoder_output.size(1))
        ):
            raise ValueError(
                "SequenceExpansion cross_attention_mask must match target and encoder lengths."
            )
        if (
            cross_mask.dtype != torch.bool and not cross_mask.is_floating_point()
        ) or not torch.equal(cross_mask, cross_mask[..., :1, :].expand_as(cross_mask)):
            raise ValueError(
                "SequenceExpansion cross_attention_mask must use identical source restrictions for every target query."
            )
        if (
            cross_mask.is_floating_point()
            and not (cross_mask.isfinite() | cross_mask.isneginf()).all()
        ):
            raise ValueError(
                "SequenceExpansion cross_attention_mask must contain finite values or -inf."
            )


class TransformerEncoderBlockValidator(TransformerExpansionBlockValidator):
    pass


class TransformerDecoderBlockValidator(TransformerExpansionBlockValidator):
    DECODER = True
