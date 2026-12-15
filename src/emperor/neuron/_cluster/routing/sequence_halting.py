"""Lift an image-level halting decision onto its entire token sequence."""

from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import Tensor

from emperor.halting import (
    AdaptiveComputationTimeState,
    ContinuousStabilityConfig,
    HaltingBase,
    HaltingHiddenStateModeOptions,
    HaltingStateBase,
    PredictionConfig,
    SoftHaltingState,
    StickBreakingState,
    StoppingSession,
)
from emperor.neuron._cluster.routing.halting import NeuronHaltingLifecycle
from emperor.neuron._cluster.routing.sequence_tokens import SequenceTokens


class SequenceHalting:
    def __init__(
        self,
        model: HaltingBase[HaltingStateBase] | None,
        stopping: PredictionConfig | ContinuousStabilityConfig | None = None,
        training: bool = False,
    ) -> None:
        self.session = StoppingSession.create(stopping, training)
        self.stopped: Tensor | None = None
        self.model = model
        self.state: HaltingStateBase | None = None
        self.accumulated: Tensor | None = None
        self._soft_raw: Tensor | None = None
        self._soft_output: Tensor | None = None

    def gather_rows(self, parents: Tensor, usable: Tensor) -> None:
        self.state = NeuronHaltingLifecycle.gather_state_rows(
            self.state, parents, usable
        )
        if self.accumulated is not None:
            self.accumulated = self.accumulated.index_select(0, parents)
        if self._soft_raw is not None:
            assert self._soft_output is not None
            self._soft_raw = self._soft_raw.index_select(0, parents)
            self._soft_output = self._soft_output.index_select(0, parents)

    def update(
        self, tokens: SequenceTokens, active: Tensor, *, final_step: bool = False
    ) -> SequenceTokens:
        if self.session is not None:
            if final_step and not self.session.needs_final:
                return tokens
            self.stopped = self.session.update(tokens.hidden, active, tokens.padding)
            return tokens
        if self.model is None or not active.any():
            return tokens
        summary = tokens.summary()
        previous = self.state
        self.state, _ = NeuronHaltingLifecycle.update(
            self.model, previous, summary, summary, active, final_step=final_step
        )
        if isinstance(self.state, SoftHaltingState):
            return self._update_soft(tokens, self.state, active)
        assert isinstance(
            self.state, (StickBreakingState, AdaptiveComputationTimeState)
        )
        prior_mass = (
            previous.accumulated_halt_probabilities
            if isinstance(previous, (StickBreakingState, AdaptiveComputationTimeState))
            else 0
        )
        mass = (self.state.accumulated_halt_probabilities - prior_mass).masked_fill(
            ~active, 0
        )
        accumulating = active
        if isinstance(self.state, AdaptiveComputationTimeState):
            mass = mass.to(tokens.hidden.dtype)
            accumulating = active & (self.state.accumulated_halt_probabilities > 0)
        weighted = tokens.hidden * mass[:, None, None]
        if self.accumulated is not None:
            weighted = weighted + F.pad(
                self.accumulated, (0, 0, 0, weighted.size(1) - self.accumulated.size(1))
            )
        self.accumulated = weighted
        if self.model.hidden_state_mode == HaltingHiddenStateModeOptions.ACCUMULATED:
            hidden = weighted.where(accumulating[:, None, None], tokens.hidden)
            return replace(tokens, hidden=hidden)
        return tokens

    def _update_soft(
        self, tokens: SequenceTokens, state: SoftHaltingState, active: Tensor
    ) -> SequenceTokens:
        # Soft halting scores the previous visit before advancing to the next one.
        if self._soft_raw is None:
            self._soft_raw = self._soft_output = tokens.hidden
            self.accumulated = torch.zeros_like(tokens.hidden)
            return tokens
        assert self._soft_output is not None and self.accumulated is not None
        assert self.model is not None
        width = tokens.hidden.size(1)
        previous_raw = F.pad(self._soft_raw, (0, 0, 0, width - self._soft_raw.size(1)))
        previous_output = F.pad(
            self._soft_output, (0, 0, 0, width - self._soft_output.size(1))
        )
        accumulated = F.pad(
            self.accumulated, (0, 0, 0, width - self.accumulated.size(1))
        )
        mass = state.halt_probability.masked_fill(~active, 0)
        self.accumulated = accumulated + previous_raw * mass[:, None, None]
        continuing = (active & ~state.halt_mask)[:, None, None]
        output = (
            self.accumulated
            + state.continuation_probability[:, None, None] * tokens.hidden
        )
        self._soft_raw = torch.where(continuing, tokens.hidden, previous_raw)
        self._soft_output = torch.where(
            continuing, output.type_as(previous_output), previous_output
        )
        if self.model.hidden_state_mode == HaltingHiddenStateModeOptions.ACCUMULATED:
            return replace(
                tokens,
                hidden=self._soft_output.where(active[:, None, None], tokens.hidden),
            )
        return tokens

    def halt_mask(self, tokens: SequenceTokens) -> Tensor:
        if self.stopped is not None:
            return self.stopped
        return NeuronHaltingLifecycle.halt_mask_tensor(
            self.state, tokens.hidden.size(0), tokens.hidden.device
        )

    def finish(
        self,
        tokens: SequenceTokens,
        raw: SequenceTokens,
        escaped: Tensor,
        beam_path_probabilities: Tensor | None = None,
    ) -> tuple[SequenceTokens, Tensor | None]:
        if self.state is None:
            return tokens, None
        assert self.model is not None
        _, ponder = NeuronHaltingLifecycle.finalize(
            self.model, self.state, raw.summary(), beam_path_probabilities
        )
        if isinstance(self.state, SoftHaltingState):
            assert self._soft_output is not None
            hidden = tokens.hidden.where(escaped[:, None, None], self._soft_output)
            return replace(tokens, hidden=hidden), ponder
        assert isinstance(
            self.state, (StickBreakingState, AdaptiveComputationTimeState)
        )
        assert self.state.halt_mask is not None
        remaining = (1 - self.state.accumulated_halt_probabilities).masked_fill(
            self.state.halt_mask, 0
        )
        assert self.accumulated is not None
        if isinstance(self.state, AdaptiveComputationTimeState):
            remaining = remaining.to(raw.hidden.dtype)
        hidden = self.accumulated + remaining[:, None, None] * raw.hidden
        hidden = tokens.hidden.where(escaped[:, None, None], hidden)
        return replace(tokens, hidden=hidden), ponder
