from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor

from emperor._validation import DistributedForward
from emperor.halting._base import HaltingBase, HaltingStateBase
from emperor.halting._config import (
    AdaptiveComputationTimeConfig,
    HaltingHiddenStateModeOptions,
)
from emperor.halting._validation import AdaptiveComputationTimeValidator
from emperor.layers import LayerStack


@dataclass
class AdaptiveComputationTimeState(HaltingStateBase):
    halt_mask: Tensor | None = field()
    accumulated_halt_probabilities: Tensor
    accumulated_hidden: Tensor = field()
    output_hidden: Tensor = field()
    continuation_probability: Tensor = field()
    step_count: Tensor
    raw_hidden: Tensor
    step_mass: Tensor | None = field(
        default=None, init=False, repr=False, compare=False
    )


class AdaptiveComputationTime(HaltingBase[AdaptiveComputationTimeState]):
    VALIDATOR = AdaptiveComputationTimeValidator
    supports_minimum_step_delay = True
    supports_forced_remainder = True
    requires_nonterminal_proposal = True
    tracks_own_trajectory = True

    def __init__(
        self,
        cfg: AdaptiveComputationTimeConfig,
        overrides: AdaptiveComputationTimeConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg: AdaptiveComputationTimeConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)
        assert self.cfg.input_dim is not None
        assert self.cfg.min_steps is not None
        assert self.cfg.threshold is not None
        assert self.cfg.hidden_state_mode is not None
        self.input_dim: int = self.cfg.input_dim
        self.min_steps: int = self.cfg.min_steps
        self.threshold: float = self.cfg.threshold
        self.hidden_state_mode = self.cfg.hidden_state_mode
        self.ponder_cost_weight = 0.0
        assert self.cfg.halting_gate_config is not None
        self.halting_gate_config = self.cfg.halting_gate_config
        override = type(self.halting_gate_config)(input_dim=self.input_dim)
        gate = self.halting_gate_config.build(overrides=override)
        if not isinstance(gate, LayerStack):
            raise TypeError("ACT requires a layer stack gate.")
        self.halting_gate_model = gate

    def score(self, hidden: Tensor) -> Tensor:
        """Return one logit per already eligible position."""
        return self.halting_gate_model.forward_hidden(hidden).squeeze(-1)

    def _score_eligible(self, hidden: Tensor, eligible: Tensor) -> Tensor:
        return self.score(hidden[eligible])

    def update_halting_state(
        self,
        previous_state: AdaptiveComputationTimeState | None,
        model_hidden_state: Tensor,
        *,
        final_step: bool = False,
        valid: Tensor | None = None,
    ) -> tuple[AdaptiveComputationTimeState, Tensor]:
        # A rank with no eligible positions skips prediction entirely.
        if not final_step and (previous_state is not None or self.min_steps == 1):
            DistributedForward.check_conditional(self.halting_gate_model)
        return self.transition(
            previous_state,
            model_hidden_state,
            input_dim=self.input_dim,
            min_steps=self.min_steps,
            threshold=self.threshold,
            hidden_state_mode=self.hidden_state_mode,
            score=self._score_eligible,
            final_step=final_step,
            valid=valid,
        )

    @classmethod
    def transition(
        cls,
        previous_state: AdaptiveComputationTimeState | None,
        hidden: Tensor,
        *,
        input_dim: int,
        min_steps: int,
        threshold: float,
        hidden_state_mode: HaltingHiddenStateModeOptions | None,
        score: Callable[[Tensor, Tensor], Tensor],
        final_step: bool,
        valid: Tensor | None,
    ) -> tuple[AdaptiveComputationTimeState, Tensor]:
        """Advance one aligned state, even when different gates score its rows."""
        cls.VALIDATOR.validate_hidden_tensor(hidden, input_dim)
        if not hidden.is_floating_point() or type(final_step) is not bool:
            raise ValueError("Expected floating hidden states and a Boolean cap flag.")
        if valid is None:
            valid = torch.ones_like(hidden[..., 0], dtype=torch.bool)
        if valid.shape != hidden.shape[:-1] or valid.dtype != torch.bool:
            raise ValueError("Expected one validity flag per position.")
        if previous_state is None:
            spent = hidden.new_zeros(
                valid.shape,
                dtype=torch.float64 if hidden.dtype == torch.float64 else torch.float32,
            )
            accumulated = torch.zeros_like(hidden)
            steps = torch.zeros_like(valid, dtype=torch.long)
            halted = ~valid
            prior = hidden
        else:
            cls.VALIDATOR.validate_tensor_shape(
                hidden, previous_state.output_hidden.shape, "hidden"
            )
            assert previous_state.halt_mask is not None
            spent = previous_state.accumulated_halt_probabilities
            accumulated = previous_state.accumulated_hidden
            steps = (
                previous_state.step_count + (valid & ~previous_state.halt_mask).long()
            )
            halted = previous_state.halt_mask
            prior = previous_state.output_hidden
        active = valid & ~halted
        if not hidden.masked_fill(~active.unsqueeze(-1), 0).isfinite().all():
            raise ValueError("Nonfinite active ACT state.")
        eligible = active & (steps >= min_steps - 1)
        probability = torch.zeros_like(spent)
        if not final_step and eligible.any():
            logits = score(hidden, eligible)
            if not logits.isfinite().all():
                raise ValueError("Nonfinite ACT logit.")
            probability = probability.masked_scatter(
                eligible, logits.to(spent.dtype).sigmoid()
            )
        crossing = active & (final_step | (spent + probability >= threshold))
        mass = torch.where(crossing, 1 - spent, probability)
        accumulated = accumulated + mass.unsqueeze(-1) * hidden.masked_fill(
            ~active.unsqueeze(-1), 0
        )
        spent = spent + mass
        candidate = hidden
        if hidden_state_mode == HaltingHiddenStateModeOptions.ACCUMULATED:
            candidate = torch.where(
                eligible.unsqueeze(-1), accumulated.to(hidden.dtype), hidden
            )
        output = torch.where(active.unsqueeze(-1), candidate, prior)
        state = AdaptiveComputationTimeState(
            halt_mask=halted | crossing,
            accumulated_halt_probabilities=spent,
            accumulated_hidden=accumulated,
            output_hidden=output,
            continuation_probability=1 - spent,
            step_count=steps,
            raw_hidden=hidden,
        )
        state.valid_mask = valid
        state.step_mass = mass
        return state, output

    def finalize_weighted_accumulation(
        self, state: AdaptiveComputationTimeState, current_hidden: Tensor
    ) -> tuple[Tensor, Tensor]:
        self.VALIDATOR.validate_tensor_shape(
            current_hidden, state.output_hidden.shape, "current_hidden"
        )
        remaining = state.continuation_probability.unsqueeze(-1)
        raw = (
            state.raw_hidden
            if self.hidden_state_mode == HaltingHiddenStateModeOptions.ACCUMULATED
            else current_hidden
        )
        result = state.accumulated_hidden + remaining * raw.masked_fill(
            (remaining == 0), 0
        )
        result = torch.where(
            state.valid_mask.unsqueeze(-1),
            result.to(current_hidden.dtype),
            current_hidden,
        )
        state.raw_ponder_loss = result.new_zeros(())
        return result, state.raw_ponder_loss
