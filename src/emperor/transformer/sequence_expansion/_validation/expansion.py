"""Validate the count predictor, its inputs, and expansion placement."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor._validation import _configuration_visits

if TYPE_CHECKING:
    from emperor.config import ConfigBase
    from emperor.layers import RecurrentCompositionConfig
    from emperor.transformer.sequence_expansion._config import SequenceExpansionConfig
    from emperor.transformer.sequence_expansion._model import SequenceExpansion


class SequenceExpansionValidator:
    @staticmethod
    def validate_fixed_token_output(config: ConfigBase, operation: str) -> None:
        for visit in _configuration_visits(config, operation):
            if getattr(visit.config, "sequence_expansion_config", None) is not None:
                raise ValueError(
                    f"{operation} requires unchanged token positions and sequence "
                    "lengths, but Sequence Expansion changes them. Disable expansion "
                    "on this output stack or use an expansion-aware task."
                )

    @staticmethod
    def validate_recurrent_placement(
        config: SequenceExpansionConfig,
        *,
        path: str,
        recurrent_config: RecurrentCompositionConfig,
    ) -> None:
        from emperor.layers import AdditiveResidualConfig

        if recurrent_config.compression_config is not None:
            raise ValueError(
                f"Sequence Expansion inside a compressed recurrent block changes slot positions at {path}."
            )
        for name in ("halting_config", "memory_config", "gate_config"):
            if getattr(recurrent_config, name, None) is not None:
                raise ValueError(
                    f"SequenceExpansion does not support recurrent {name} at {path}."
                )
        residual = recurrent_config.residual_config
        if residual is not None and type(residual) is not AdditiveResidualConfig:
            raise ValueError(
                "SequenceExpansion supports additive recurrent residual connections only."
            )

    @classmethod
    def validate_config(cls, cfg: SequenceExpansionConfig) -> None:
        if type(cfg.embedding_dim) is not int or cfg.embedding_dim <= 0:
            raise ValueError(
                "SequenceExpansion embedding_dim must be a positive integer."
            )
        cls.validate_template(cfg)

    @classmethod
    def validate_template(cls, cfg: object) -> None:
        """Check settings known before the enclosing block binds its width."""
        from emperor.transformer.sequence_expansion._config import (
            SequenceExpansionConfig,
        )

        if not isinstance(cfg, SequenceExpansionConfig):
            raise TypeError(
                "sequence_expansion_config must be SequenceExpansionConfig or None."
            )
        if type(cfg.max_new_tokens) is not int or cfg.max_new_tokens <= 0:
            raise ValueError(
                "SequenceExpansion max_new_tokens must be a positive integer."
            )
        cls._validate_predictor_config(cfg.model_config)
        cls._validate_position_config(cfg.positional_embedding_config)

    @staticmethod
    def _validate_predictor_config(config: object) -> None:
        from emperor.config import ConfigBase

        if config is None:
            raise ValueError(
                "SequenceExpansion model_config is required to predict token counts."
            )
        if not isinstance(config, ConfigBase):
            raise TypeError("SequenceExpansion model_config must be a ConfigBase.")

    @staticmethod
    def _validate_position_config(config: object) -> None:
        from emperor.embedding.absolute import (
            TextLearnedPositionalEmbeddingConfig,
            TextSinusoidalPositionalEmbeddingConfig,
        )

        if config is not None and not isinstance(
            config,
            (
                TextLearnedPositionalEmbeddingConfig,
                TextSinusoidalPositionalEmbeddingConfig,
            ),
        ):
            raise TypeError(
                "SequenceExpansion positional_embedding_config must supply learned "
                "or sinusoidal text positions, or None."
            )

    @staticmethod
    def validate_model(model: object) -> None:
        if not isinstance(model, torch.nn.Module):
            raise TypeError(
                "SequenceExpansion model_config must build a torch.nn.Module."
            )

    @classmethod
    def validate_prediction(
        cls, model: SequenceExpansion, state: object, context: Tensor
    ) -> None:
        from emperor.layers import LayerState

        if not isinstance(state, LayerState):
            raise TypeError("SequenceExpansion count predictor must return LayerState.")
        cls._validate_logits(state.hidden, context, model.max_new_tokens)
        cls._validate_loss(state.loss, context)

    @staticmethod
    def _validate_logits(logits: object, context: Tensor, max_new_tokens: int) -> None:
        if (
            not isinstance(logits, torch.Tensor)
            or logits.shape != (context.size(0), max_new_tokens)
            or not logits.is_floating_point()
            or logits.device != context.device
            or not logits.isfinite().all()
        ):
            raise ValueError(
                "SequenceExpansion count predictor must return finite floating [batch, max_new_tokens] logits on the context device."
            )

    @staticmethod
    def _validate_loss(loss: object, context: Tensor) -> None:
        if loss is not None and (
            not isinstance(loss, torch.Tensor)
            or not loss.is_floating_point()
            or loss.device != context.device
            or not loss.isfinite().all()
        ):
            raise ValueError(
                "SequenceExpansion count predictor loss must be a finite floating tensor on the context device."
            )

    @classmethod
    def validate_inputs(
        cls,
        cfg: SequenceExpansion | SequenceExpansionConfig,
        hidden: Tensor,
        padding: Tensor | None,
    ) -> None:
        cls._validate_hidden(cfg.embedding_dim, hidden)
        cls._validate_padding_mask(hidden, padding)

    @staticmethod
    def _validate_hidden(embedding_dim: int | None, hidden: object) -> None:
        if (
            not isinstance(hidden, torch.Tensor)
            or hidden.ndim != 3
            or not hidden.is_floating_point()
            or hidden.size(-1) != embedding_dim
            or hidden.size(0) == 0
            or hidden.size(1) == 0
        ):
            raise ValueError(
                "SequenceExpansion requires nonempty floating [batch, sequence, embedding_dim] input."
            )
        if not hidden.isfinite().all():
            raise ValueError("SequenceExpansion hidden input must be finite.")

    @staticmethod
    def _validate_padding_mask(hidden: Tensor, padding: object) -> None:
        if padding is None:
            return
        if (
            not isinstance(padding, torch.Tensor)
            or padding.shape != hidden.shape[:2]
            or padding.device != hidden.device
        ):
            raise ValueError(
                "SequenceExpansion padding mask must match input shape and device."
            )
        if padding.dtype != torch.bool and (
            not padding.is_floating_point()
            or not ((padding == 0) | padding.isneginf()).all()
        ):
            raise ValueError(
                "SequenceExpansion padding mask must be Boolean or contain only 0/-inf."
            )
        if (padding != 0).all(dim=1).any():
            raise ValueError(
                "SequenceExpansion requires a valid context position in every sample."
            )

    @staticmethod
    def validate_position_offset(
        hidden: Tensor, padding_mask: Tensor, position_offset: object
    ) -> None:
        if position_offset is not None and (
            not isinstance(position_offset, torch.Tensor)
            or position_offset.shape != (hidden.size(0),)
            or position_offset.dtype != torch.long
            or position_offset.device != hidden.device
            or (position_offset < (~padding_mask).sum(1)).any()
        ):
            raise ValueError(
                "position_offset must contain valid full-sequence token counts."
            )
