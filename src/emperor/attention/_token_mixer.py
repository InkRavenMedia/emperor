from copy import deepcopy
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor.attention._ops.projection import ProjectionPlan
from emperor.attention._runtime import AttentionProjectionState
from emperor.attention._token_validation import (
    LearnedTokenMixerValidator,
    TokenMixerValidator,
)
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.attention._config import LearnedTokenMixerConfig, TokenMixerConfig


class TokenMixer(Module):
    """Self-only token transformation. The Transformer owns residuals and channel mixing."""

    VALIDATOR = TokenMixerValidator

    def __init__(
        self, cfg: "TokenMixerConfig", overrides: "TokenMixerConfig | None" = None
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_overrides(cfg, overrides)
        self.cfg = deepcopy(self._override_config(cfg, overrides))
        self.embedding_dim = cast(int, self.cfg.embedding_dim)
        self.sequence_length = cast(int, self.cfg.sequence_length)
        self.batch_first_flag = cast(bool, self.cfg.batch_first_flag)
        self.causal_attention_mask_flag = self.cfg.causal_attention_mask_flag is True
        self.VALIDATOR.validate_config(self.cfg)
        self._build_mixer()
        if self.cfg.target_dtype is not None:
            self.to(dtype=self.cfg.target_dtype)

    def _build_mixer(self) -> None:
        """Register parameters and child modules if the transform needs them."""

    def _mix(
        self, tokens: Tensor, excluded: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        raise NotImplementedError

    def validate_attention_masks(
        self,
        query: Tensor,
        source: Tensor,
        key_padding_mask: Tensor | None,
        attention_mask: Tensor | None,
    ) -> None:
        self.VALIDATOR.validate_forward_inputs(
            self, query, source, source, key_padding_mask, attention_mask, None, None
        )

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        k_padding_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        static_k: Tensor | None = None,
        static_v: Tensor | None = None,
    ) -> tuple[Tensor, None, Tensor | None]:
        self.VALIDATOR.validate_forward_inputs(
            self, q, k, v, k_padding_mask, attention_mask, static_k, static_v
        )
        tokens, excluded = self._prepare_tokens(q, k_padding_mask)
        output, loss = self._mix(tokens, excluded)
        return self._restore_output(q, output, excluded), None, loss

    def _prepare_tokens(
        self, q: Tensor, k_padding_mask: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        tokens = q
        if q.ndim == 2:
            tokens = q.unsqueeze(0)
        elif not self.batch_first_flag:
            tokens = q.transpose(0, 1)
        excluded = None
        if k_padding_mask is not None:
            excluded = (
                k_padding_mask
                if k_padding_mask.dtype == torch.bool
                else k_padding_mask.isneginf()
            )
            excluded = excluded.reshape(tokens.shape[:2])
            tokens = tokens.masked_fill(excluded.unsqueeze(-1), 0)
        return tokens, excluded

    def _restore_output(
        self, q: Tensor, output: Tensor, excluded: Tensor | None
    ) -> Tensor:
        if excluded is not None:
            output = output.masked_fill(excluded.unsqueeze(-1), 0)
        if q.ndim == 2:
            output = output.squeeze(0)
        elif not self.batch_first_flag:
            output = output.transpose(0, 1)
        return output.to(dtype=q.dtype)


class LearnedTokenMixer(TokenMixer):
    """Build fresh channel models from the actual roles of a self-only mixer."""

    cfg: "LearnedTokenMixerConfig"
    VALIDATOR = LearnedTokenMixerValidator
    input_model: nn.Module
    output_model: nn.Module

    def _build_mixer(self) -> None:
        self.projections = ProjectionPlan(self.cfg)
        for role, (input_dim, output_dim) in self.cfg.projection_shapes().items():
            template = self.cfg.projection_template(role)
            assert template is not None
            child = self.projections.build_projection(template, input_dim, output_dim)
            self.add_module(f"{role}_model", child)

    def _projection_state(self, excluded: Tensor | None) -> AttentionProjectionState:
        return self.projections.state(self, excluded, query_padding=excluded)

    def _project(
        self, tokens: Tensor, model: nn.Module, state: AttentionProjectionState
    ) -> Tensor:
        result = self.projections.project(
            model, tokens.reshape(-1, tokens.size(-1)), state
        )
        return result.reshape(*tokens.shape[:-1], -1)
