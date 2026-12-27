from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ..session import TaskReadout
from .prediction import StoppingThresholdValidationMixin

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers import LayerState

    from ..position import JustOnTimeConfig, TokenConvergenceState


class PixelEntropyValidator(StoppingThresholdValidationMixin):
    @staticmethod
    def validate_pixel_logits(pixel_logits: Tensor, valid: Tensor) -> None:
        if (
            pixel_logits.ndim < 3
            or valid.shape != pixel_logits.shape[:-1]
            or valid.dtype != torch.bool
        ):
            raise ValueError(
                "Expected aligned categorical pixels and a Boolean spatial mask."
            )


class TokenConvergenceValidator(StoppingThresholdValidationMixin):
    @classmethod
    def validate_kl_threshold(cls, kl_threshold: float) -> None:
        cls.validate_threshold(kl_threshold)
        if kl_threshold == 0:
            raise ValueError("Token convergence requires a positive KL threshold.")

    @staticmethod
    def validate_conditional_readout() -> None:
        TaskReadout.check_bound_modules()

    @staticmethod
    def validate_input(state: LayerState, training: bool) -> None:
        if not hasattr(state, "target_key_padding_mask"):
            raise ValueError("Token convergence requires a decoder.")
        if not training:
            TaskReadout.require()

    @staticmethod
    def validate_hidden_rows(hidden: Tensor, valid: Tensor) -> None:
        if valid.shape != hidden.shape[:2] or hidden.ndim != 3:
            raise ValueError("Expected aligned hidden rows and padding.")

    @staticmethod
    def validate_token_logits(hidden: Tensor, logits: Tensor, valid: Tensor) -> None:
        if (
            hidden.ndim != 3
            or logits.ndim != 3
            or hidden.shape[:2] != valid.shape
            or logits.shape[:2] != valid.shape
            or valid.dtype != torch.bool
        ):
            raise ValueError(
                "Expected aligned hidden rows, token logits and Boolean mask."
            )

    @staticmethod
    def validate_token_history(
        state: TokenConvergenceState | None,
        hidden: Tensor,
        valid: Tensor,
        current: Tensor | None = None,
    ) -> None:
        if state is not None and (
            (current is not None and current.shape != state.previous.shape)
            or hidden.shape != state.output_hidden.shape
            or not torch.equal(valid, state.valid_mask)
        ):
            raise ValueError(
                "Token convergence requires fixed positions and vocabulary."
            )


class TokenCommitmentValidator(StoppingThresholdValidationMixin):
    @classmethod
    def validate_commitment_schedule(cls, config: JustOnTimeConfig) -> None:
        if type(config.radius) is not int or config.radius < 1:
            raise ValueError("radius must be a positive integer.")
        for value in (config.minimum, config.maximum, config.decay):
            cls.validate_threshold(value)
        if not 0 < config.decay <= 1 or not 1 <= config.minimum < config.maximum:
            raise ValueError("Expected 0 < decay <= 1 and 1 <= minimum < maximum.")

    @staticmethod
    def validate_token_scores(tokens: Tensor, logits: Tensor) -> None:
        if (
            tokens.ndim != 2
            or tokens.dtype != torch.long
            or logits.ndim != 3
            or logits.shape[:2] != tokens.shape
            or not logits.is_floating_point()
        ):
            raise ValueError("Expected integer token IDs and aligned class logits.")

    @staticmethod
    def validate_decoding_masks(
        tokens: Tensor,
        valid: Tensor,
        resolved: Tensor,
        eligible: Tensor,
        scheduled: Tensor,
    ) -> None:
        if any(
            mask.dtype != torch.bool or mask.shape != tokens.shape
            for mask in (valid, resolved, eligible, scheduled)
        ):
            raise ValueError("Expected aligned Boolean decoding masks.")

    @staticmethod
    def validate_scheduled_transfers(scheduled: Tensor, candidates: Tensor) -> None:
        if (scheduled & ~candidates).any():
            raise ValueError("Scheduled transfers must be eligible unresolved tokens.")
