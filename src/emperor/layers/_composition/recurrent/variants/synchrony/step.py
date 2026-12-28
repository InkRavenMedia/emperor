from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.validation.synchrony import (
    SynchronyValidator,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._composition.recurrent.variants.synchrony.neurons import (
    PairAccumulator,
    PrivateNeuronModels,
)
from emperor.layers._composition.recurrent.variants.synchrony.state import (
    PairStatistics,
    SynchronyOutput,
    SynchronyState,
)

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.variants.standard.state import (
        StandardRecurrentState,
    )
    from emperor.layers._composition.recurrent.variants.synchrony.config import (
        SynchronyRecurrentConfig,
    )
    from emperor.layers._state import LayerState


class SynchronyStep(ReasoningStep):
    VALIDATOR = SynchronyValidator

    def __init__(self, cfg: SynchronyRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        self.requires_sequence_input = True
        self.scale = 1 / math.sqrt(width)
        self.initial_activation = nn.Parameter(
            torch.empty(width).uniform_(-self.scale, self.scale)
        )
        bound = 1 / math.sqrt(width + cfg.history_length)
        self.initial_history = nn.Parameter(
            torch.empty(width, cfg.history_length).uniform_(-bound, bound)
        )
        self.neurons = PrivateNeuronModels(
            width, cfg.history_length, cfg.neuron_hidden_dim
        )
        action_count = cfg.selected_neurons(True)
        self.action = PairAccumulator(action_count, width - action_count)
        self.answer = PairAccumulator(cfg.selected_neurons(False), 0)
        self.query = RecurrentProjection(
            cfg.query_config, self.action.indices.size(1), width
        )
        self.key = RecurrentProjection(cfg.observation_config, width, width)
        self.value = RecurrentProjection(cfg.observation_config, width, width)
        self.synapse_input = RecurrentProjection(
            cfg.synapse_input_config, 2 * width, width
        )
        self.readout = RecurrentProjection(
            cfg.readout_config, self.answer.indices.size(1), width
        )
        self.max_elements = cfg.max_synchrony_elements
        self.per_site = max(
            self.action.indices.size(1),
            self.answer.indices.size(1),
            width * cfg.history_length,
            2 * width * (cfg.neuron_hidden_dim or 1),
        )

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> SynchronyState:
        hidden = state.hidden
        first = hidden.movedim(self._batch_axis(hidden), 0)
        layout = RecurrentSequenceLayout(replace(state, hidden=first))
        cast(type[SynchronyValidator], self.VALIDATOR).validate_bank(
            first, layout.requires_prefixes(False), self.per_site, self.max_elements
        )
        activation = self.initial_activation.to(hidden).expand_as(hidden)
        history = self.initial_history.to(hidden).expand(*hidden.shape, -1)
        return SynchronyState(
            fixed_input=hidden,
            hidden=torch.zeros_like(hidden),
            context_state=state,
            loss=state.loss if include_caller_loss else None,
            transition_index=0,
            residual_state=self.pipeline.new_recurrent_residual_state(hidden),
            history=history,
            activation=activation,
            padding=layout.token_padding_mask(),
            action_stats=None,
            answer_stats=self.answer(activation, None),
        )

    def _observe(self, state: SynchronyState, action: PairStatistics) -> Tensor:
        fixed = state.fixed_input
        axis = self._batch_axis(fixed)
        first = fixed.movedim(axis, 0)
        bank = first.reshape(first.size(0), -1, first.size(-1))
        queries = self.query(action.normalized().to(fixed.dtype)).movedim(axis, 0)
        queries = queries.reshape_as(bank) + bank
        padding = state.padding
        if padding is not None:
            padding = padding.reshape(bank.shape[:-1])
            bank = bank.masked_fill(padding.unsqueeze(-1), 0)
            queries = queries.masked_fill(padding.unsqueeze(-1), 0)
        scores = (queries @ self.key(bank).transpose(-1, -2)) * self.scale
        if padding is not None:
            scores = scores.masked_fill(padding.unsqueeze(1), -torch.inf)
        # A zero-valued alternative allows action-dependent observations
        # for one-site banks and finite attention for fully padded items.
        scores = torch.cat((scores, torch.zeros_like(scores[..., :1])), dim=-1)
        attended = scores.softmax(-1)[..., :-1] @ self.value(bank)
        return attended.reshape_as(first).movedim(0, axis)

    def _mask(self, hidden: Tensor, state: SynchronyState) -> Tensor:
        if state.padding is None:
            return hidden
        mask = state.padding.movedim(0, self._batch_axis(hidden))
        return hidden.masked_fill(mask.unsqueeze(-1), 0)

    def compute_output(
        self,
        recurrent_state: StandardRecurrentState,
        target_state: StandardRecurrentState | None = None,
    ) -> SynchronyOutput:
        current = cast(SynchronyState, recurrent_state)
        action = self.action(current.activation, current.action_stats)
        observation = self._observe(current, action)
        synapse = self.synapse_input(
            torch.cat((observation, current.activation), dim=-1)
        )
        synapse = self._mask(synapse, current)
        result = self.pipeline.process_recurrent_transition(
            current.layer_state_for_transition(synapse),
            run_model=self._run_block,
            recurrent_state=current,
            previous_hidden=current.activation,
            target_state=target_state,
        )
        cast(type[SynchronyValidator], self.VALIDATOR).validate_alignment(
            result.hidden, current.activation
        )
        history = torch.cat(
            (current.history[..., 1:], result.hidden.unsqueeze(-1)), dim=-1
        )
        activated = self.neurons(history)
        answer = self.answer(activated, current.answer_stats)
        readout = self.readout(answer.normalized().to(activated.dtype))
        return SynchronyOutput(
            hidden=self._mask(readout, current),
            loss=result.loss,
            history=history,
            activation=activated,
            action_stats=action,
            answer_stats=answer,
        )

    def update_state(
        self,
        recurrent_state: StandardRecurrentState,
        output_state: LayerState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> SynchronyState:
        result = cast(SynchronyOutput, output_state)
        answer = replace(
            recurrent_state.context_state,
            hidden=result.hidden,
            loss=result.loss,
            halting_state=None,
        )
        updated = super().update_state(
            recurrent_state, answer, tracks_gradients, observe_transition
        )
        return replace(
            cast(SynchronyState, updated),
            history=result.history,
            activation=result.activation,
            action_stats=result.action_stats,
            answer_stats=result.answer_stats,
        )
