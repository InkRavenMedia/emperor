from dataclasses import dataclass

import torch
from torch import Tensor

from emperor.halting._base import HaltingStateBase
from emperor.layers import LayerState
from emperor.nn import ForwardSchedule

from .prediction import PredictionConfig, PredictionHistory
from .session import TaskReadout


@dataclass(frozen=True)
class PixelEntropyConfig:
    entropy_threshold: float = 0.05

    def __post_init__(self) -> None:
        PredictionConfig.validate_threshold(self.entropy_threshold)

    @torch.no_grad()
    def ready(self, pixel_logits: Tensor, valid: Tensor) -> Tensor:
        if (
            pixel_logits.ndim < 3
            or valid.shape != pixel_logits.shape[:-1]
            or valid.dtype != torch.bool
        ):
            raise ValueError(
                "Expected aligned categorical pixels and a Boolean spatial mask."
            )
        logits = pixel_logits.masked_fill(~valid.unsqueeze(-1), 0)
        entropy = PredictionHistory.entropy(PredictionHistory.distribution(logits))
        count = valid.flatten(1).sum(-1)
        mean = entropy.masked_fill(~valid, 0).flatten(1).sum(-1) / count.clamp_min(1)
        return (count > 0) & (mean < self.entropy_threshold)


@dataclass
class TokenConvergenceState(HaltingStateBase):
    step: int
    previous: Tensor
    depths: Tensor


@dataclass(frozen=True)
class TokenConvergenceConfig:
    kl_threshold: float

    def __post_init__(self) -> None:
        PredictionConfig.validate_threshold(self.kl_threshold)
        if self.kl_threshold == 0:
            raise ValueError("Token convergence requires a positive KL threshold.")

    @staticmethod
    def validate_conditional_readout() -> None:
        # A compressed decoder can skip this policy on a fully padded rank.
        TaskReadout.check_bound_modules()

    @staticmethod
    def validate_input(state: LayerState, training: bool) -> None:
        if not hasattr(state, "target_key_padding_mask"):
            raise ValueError("Token convergence requires a decoder.")
        if not training:
            TaskReadout.require()

    def check_answer(
        self,
        state: HaltingStateBase | None,
        previous: Tensor,
        output: LayerState,
        final_step: bool,
    ) -> tuple[TokenConvergenceState, Tensor]:
        assert state is None or isinstance(state, TokenConvergenceState)
        padding = getattr(output, "target_key_padding_mask", None)
        valid = torch.ones_like(output.hidden[..., 0], dtype=torch.bool)
        if padding is not None:
            valid = ~padding if padding.dtype == torch.bool else ~padding.isneginf()
        if valid.shape != output.hidden.shape[:2] or output.hidden.ndim != 3:
            raise ValueError("Expected aligned hidden rows and padding.")
        if final_step:
            if state is not None and (
                output.hidden.shape != state.output_hidden.shape
                or not torch.equal(valid, state.valid_mask)
            ):
                raise ValueError(
                    "Token convergence requires fixed positions and vocabulary."
                )
            if state is None:
                selected = output.hidden
                depths = valid.long()
                step = 1
            else:
                selected = torch.where(
                    (state.depths > 0).unsqueeze(-1), state.output_hidden, output.hidden
                )
                step = state.step + 1
                depths = state.depths.masked_fill(valid & (state.depths == 0), step)
            result = TokenConvergenceState(step, output.hidden.new_empty(0), depths)
            result.valid_mask = valid
            result.output_hidden = selected
            result.halt_mask = torch.ones_like(valid)
            return result, output.hidden
        with torch.no_grad(), ForwardSchedule.freeze():
            logits = TaskReadout.require()(output.hidden, padding)
        updated = self.advance(
            state, output.hidden, logits, valid, final_step=final_step
        )
        return updated, output.hidden

    def advance(
        self,
        state: TokenConvergenceState | None,
        hidden: Tensor,
        logits: Tensor,
        valid: Tensor,
        *,
        final_step: bool = False,
    ) -> TokenConvergenceState:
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
        current = PredictionHistory.distribution(
            logits.detach().masked_fill(~valid.unsqueeze(-1), 0)
        )
        if state is None:
            step = 1
            depths = torch.zeros_like(valid, dtype=torch.long)
            selected = hidden
            stable = torch.zeros_like(valid)
        else:
            if (
                current.shape != state.previous.shape
                or hidden.shape != state.output_hidden.shape
                or not torch.equal(valid, state.valid_mask)
            ):
                raise ValueError(
                    "Token convergence requires fixed positions and vocabulary."
                )
            step = state.step + 1
            depths = state.depths
            selected = torch.where(
                (depths > 0).unsqueeze(-1), state.output_hidden, hidden
            )
            stable = (
                PredictionHistory.divergence(current, state.previous)
                < self.kl_threshold
            )
        depths = depths.masked_fill(valid & (depths == 0) & (stable | final_step), step)
        result = TokenConvergenceState(step, current, depths)
        result.valid_mask = valid.clone()
        result.halt_mask = (depths > 0) | ~valid
        result.output_hidden = selected
        return result


@dataclass(frozen=True)
class TokenCommitment:
    tokens: Tensor
    resolved: Tensor
    done: Tensor


@dataclass(frozen=True)
class JustOnTimeConfig:
    radius: int = 8
    decay: float = 0.5
    minimum: float = 1.0
    maximum: float = 90.0

    def __post_init__(self) -> None:
        if type(self.radius) is not int or self.radius < 1:
            raise ValueError("radius must be a positive integer.")
        for value in (self.minimum, self.maximum, self.decay):
            PredictionConfig.validate_threshold(value)
        if not 0 < self.decay <= 1 or not 1 <= self.minimum < self.maximum:
            raise ValueError("Expected 0 < decay <= 1 and 1 <= minimum < maximum.")

    @torch.no_grad()
    def commit(
        self,
        tokens: Tensor,
        logits: Tensor,
        valid: Tensor,
        resolved: Tensor,
        eligible: Tensor,
        *,
        scheduled: Tensor | None = None,
    ) -> TokenCommitment:
        if (
            tokens.ndim != 2
            or tokens.dtype != torch.long
            or logits.ndim != 3
            or logits.shape[:2] != tokens.shape
            or not logits.is_floating_point()
        ):
            raise ValueError("Expected integer token IDs and aligned class logits.")
        if scheduled is None:
            scheduled = torch.zeros_like(valid)
        if any(
            mask.dtype != torch.bool or mask.shape != tokens.shape
            for mask in (valid, resolved, eligible, scheduled)
        ):
            raise ValueError("Expected aligned Boolean decoding masks.")
        candidates = valid & ~resolved & eligible
        if (scheduled & ~candidates).any():
            raise ValueError("Scheduled transfers must be eligible unresolved tokens.")
        if tokens.size(1) == 0:
            return TokenCommitment(
                tokens.clone(), resolved.clone(), valid.logical_not().all(1)
            )
        log_p = PredictionHistory.distribution(
            logits.double().masked_fill(~candidates.unsqueeze(-1), 0)
        )
        first, second = log_p.topk(2, -1).values.exp().unbind(-1)
        ratio = first / (second + 1e-12)
        offsets = torch.arange(
            -self.radius, self.radius + 1, device=tokens.device, dtype=torch.float64
        ).abs()
        kernel = self.decay ** (offsets - 1).clamp_min(0)
        kernel = kernel.masked_fill(offsets == 0, 0.0)
        context = (valid & resolved).double()
        weights = torch.nn.functional.conv1d(
            context[:, None], kernel[None, None], padding=self.radius
        ).squeeze(1)
        fraction = (weights / kernel.sum()).clamp_max(1)
        threshold = self.minimum + (self.maximum - self.minimum) * (1 - fraction)
        transfer = candidates & ((ratio >= threshold) | scheduled)
        updated = torch.where(transfer, log_p.argmax(-1), tokens)
        committed = resolved | transfer
        return TokenCommitment(updated, committed, (committed | ~valid).all(1))
