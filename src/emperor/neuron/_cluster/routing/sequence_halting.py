from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor

from emperor.halting import (
    AdaptiveComputationTime,
    AdaptiveComputationTimeConfig,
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

if TYPE_CHECKING:
    from emperor.neuron._cluster.routing.sequence_visits import SequenceBranches


@dataclass
class WinnerRouteACT:
    """One routing round's predictors, sharing the image-aligned ACT state."""

    config: AdaptiveComputationTimeConfig
    branches: SequenceBranches
    winners: Tensor
    scored: Tensor | None = None

    def update(
        self,
        previous: HaltingStateBase | None,
        summary: Tensor,
        active: Tensor,
        final_step: bool,
    ) -> AdaptiveComputationTimeState:
        assert self.config.input_dim is not None
        assert self.config.min_steps is not None and self.config.threshold is not None
        assert previous is None or isinstance(previous, AdaptiveComputationTimeState)
        state, _ = AdaptiveComputationTime.transition(
            previous,
            summary,
            input_dim=self.config.input_dim,
            min_steps=self.config.min_steps,
            threshold=self.config.threshold,
            hidden_state_mode=self.config.hidden_state_mode,
            score=self._score,
            final_step=final_step,
            valid=active,
        )
        return state

    def _score(self, hidden: Tensor, eligible: Tensor) -> Tensor:
        self.scored = eligible
        indices: list[Tensor] = []
        scores: list[Tensor] = []
        for branch in self.branches.outputs:
            won = self.winners[branch.rows] == branch.slots
            rows = branch.rows[won & eligible[branch.rows]]
            if not rows.numel():
                continue
            model = branch.neuron.route_halting_model
            assert model is not None
            indices.append(rows)
            scores.append(model.score(hidden.index_select(0, rows)))
        # Groups can interleave. Restore eligible image order without detaching
        # the logits or gathering any of the trajectory's differentiable state.
        return torch.cat(scores).index_select(0, torch.cat(indices).argsort())

    def trace_masks(self, halted: Tensor, winning_valid: Tensor) -> dict[str, Tensor]:
        scored = self.scored if self.scored is not None else torch.zeros_like(halted)
        return {
            "gate_scored_mask": scored,
            "threshold_halt_mask": scored & halted,
            "forced_halt_mask": winning_valid & halted & ~scored,
        }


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
        self._soft_output: SequenceTokens | None = None

    def compact_history(self, source: SequenceTokens) -> None:
        if self.accumulated is None:
            return
        order = source.padding.long().argsort(dim=1, stable=True)
        index = order.unsqueeze(-1).expand_as(source.hidden)
        self.accumulated = self.accumulated.gather(1, index)
        if self._soft_raw is not None and self._soft_output is not None:
            self._soft_raw = self._soft_raw.gather(1, index)
            previous = self._soft_output
            self._soft_output = replace(
                previous,
                hidden=previous.hidden.gather(1, index),
                padding=previous.padding.gather(1, order),
            )

    def gather_rows(self, parents: Tensor, usable: Tensor) -> None:
        self.state = NeuronHaltingLifecycle.gather_state_rows(
            self.state, parents, usable
        )
        if self.accumulated is not None:
            self.accumulated = self.accumulated.index_select(0, parents)
        if self._soft_raw is not None:
            assert self._soft_output is not None
            self._soft_raw = self._soft_raw.index_select(0, parents)
            self._soft_output = self._soft_output.rows(parents)

    def update(
        self,
        tokens: SequenceTokens,
        active: Tensor,
        *,
        final_step: bool = False,
        winners: WinnerRouteACT | None = None,
    ) -> SequenceTokens:
        if self.session is not None:
            if final_step and not self.session.needs_final:
                return tokens
            self.stopped = self.session.update(tokens.hidden, active, tokens.padding)
            return tokens
        if (self.model is None and winners is None) or not active.any():
            return tokens
        summary = tokens.summary()
        previous = self.state
        if winners is not None:
            self.state = winners.update(previous, summary, active, final_step)
        else:
            self.state, _ = NeuronHaltingLifecycle.update(
                self.model, previous, summary, summary, active, final_step=final_step
            )
        if isinstance(self.state, SoftHaltingState):
            return self._update_soft(tokens, self.state, active)
        assert isinstance(
            self.state, (StickBreakingState, AdaptiveComputationTimeState)
        )
        mass = self.state.step_mass
        if mass is None:
            mass = self.state.accumulated_halt_probabilities
            if isinstance(previous, (StickBreakingState, AdaptiveComputationTimeState)):
                mass = mass - previous.accumulated_halt_probabilities
        mass = mass.masked_fill(~active, 0)
        if isinstance(self.state, AdaptiveComputationTimeState):
            weighted = tokens.hidden * mass[:, None, None]
        else:
            weighted = HaltingBase.weight_hidden(
                tokens.hidden,
                mass,
                self.state.log_mass_delta,
                gate_dtype=self.state.gate_dtype,
            )
        if self.accumulated is not None:
            weighted = weighted + F.pad(
                self.accumulated, (0, 0, 0, weighted.size(1) - self.accumulated.size(1))
            )
        self.accumulated = weighted
        if (
            self.model is not None
            and self.model.hidden_state_mode
            == HaltingHiddenStateModeOptions.ACCUMULATED
        ):
            accumulating = active
            minimum = getattr(self.model, "min_steps", None)
            if minimum is not None and minimum > 1:
                accumulating = active & (self.state.step_indices >= minimum - 1)
            dtype = self.state.output_hidden.dtype
            hidden = weighted.to(dtype).where(
                accumulating[:, None, None], tokens.hidden
            )
            return replace(tokens, hidden=hidden)
        return tokens

    def _update_soft(
        self, tokens: SequenceTokens, state: SoftHaltingState, active: Tensor
    ) -> SequenceTokens:
        if self._soft_raw is None:
            self._soft_raw = tokens.hidden
            self._soft_output = SequenceTokens(tokens.hidden, tokens.padding)
            self.accumulated = torch.zeros_like(tokens.hidden)
            return tokens
        assert self._soft_output is not None and self.accumulated is not None
        assert self.model is not None
        width = tokens.hidden.size(1)
        previous_output = self._soft_output.pad_to(width)
        previous_raw = self._soft_raw
        accumulated = self.accumulated
        extra = width - previous_raw.size(1)
        if extra:
            previous_raw = F.pad(previous_raw, (0, 0, 0, extra))
            accumulated = F.pad(accumulated, (0, 0, 0, extra))
        mass = state.halt_probability.masked_fill(~active, 0)
        gate_dtype = state.gate_logits.dtype if state.gate_logits is not None else None
        self.accumulated = accumulated + HaltingBase.weight_hidden(
            previous_raw, mass, state.log_mass_delta, gate_dtype=gate_dtype
        )
        continuing = active & ~state.halt_mask
        output = self.accumulated + HaltingBase.weight_hidden(
            tokens.hidden,
            state.continuation_probability,
            state.log_mass_delta,
            continuation=True,
            gate_dtype=gate_dtype,
        )
        self._soft_raw = torch.where(
            continuing[:, None, None], tokens.hidden, previous_raw
        )
        candidate = SequenceTokens(
            output.type_as(previous_output.hidden), tokens.padding
        )
        self._soft_output = candidate.select_output(continuing, previous_output)
        if self.model.hidden_state_mode == HaltingHiddenStateModeOptions.ACCUMULATED:
            return tokens.select_output(~active, self._soft_output)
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
        # A winner-scored trajectory has no cluster model or ponder penalty.
        # Its whole-sequence readout uses exactly the same remainder rule below.
        ponder = None
        if self.model is not None:
            _, ponder = NeuronHaltingLifecycle.finalize(
                self.model, self.state, raw.summary(), beam_path_probabilities
            )
        if isinstance(self.state, SoftHaltingState):
            assert self._soft_output is not None
            output = self._soft_output.pad_to(tokens.hidden.size(1))
            return tokens.select_output(escaped, output), ponder
        assert isinstance(
            self.state, (StickBreakingState, AdaptiveComputationTimeState)
        )
        assert self.state.halt_mask is not None
        remaining = (1 - self.state.accumulated_halt_probabilities).masked_fill(
            self.state.halt_mask, 0
        )
        assert self.accumulated is not None
        # A runner-up can expand the sequence when all remaining winners are
        # empty, so this round skipped the usual readout padding in update().
        accumulated = self.accumulated
        extra = raw.hidden.size(1) - accumulated.size(1)
        if extra > 0:
            accumulated = F.pad(accumulated, (0, 0, 0, extra))
        hidden = accumulated + HaltingBase.weight_hidden(raw.hidden, remaining, None)
        dtype = raw.hidden.dtype
        if isinstance(self.state, StickBreakingState):
            dtype = self.state.hidden_dtype(raw.hidden)
        hidden = tokens.hidden.where(escaped[:, None, None], hidden.to(dtype))
        return replace(tokens, hidden=hidden), ponder
