from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import RecurrentSequenceLayout
from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.layers._composition.recurrent.runtime.runtime_state import (
    RecurrentRuntimeStateGuard,
)
from emperor.layers._composition.recurrent.validation.guided_particles import (
    GuidedParticlesValidator,
)
from emperor.layers._composition.recurrent.variants.guided_particles.search import (
    ParticleSearch,
)
from emperor.layers._composition.recurrent.variants.guided_particles.state import (
    GuidedParticlesLayerState,
    GuidedParticlesState,
    ParticlePopulation,
)
from emperor.layers._composition.recurrent.variants.reasoning import ReasoningStep
from emperor.layers._state import LayerState, MaskedSequenceLayerState

if TYPE_CHECKING:
    from emperor.layers._composition.recurrent.variants.guided_particles.config import (
        GuidedParticlesRecurrentConfig,
    )
    from emperor.layers._composition.recurrent.variants.standard.state import (
        StandardRecurrentState,
    )


class GuidedParticlesStep(ReasoningStep):
    """Propose every particle using a shared processor, then rank within examples."""

    VALIDATOR = GuidedParticlesValidator
    answer_initial: Tensor
    latent_initial: Tensor

    def __init__(self, cfg: GuidedParticlesRecurrentConfig) -> None:
        super().__init__(cfg)
        width = cast(int, cfg.output_dim)
        self.particle_count = cfg.particle_count
        self.latent_updates = cfg.latent_updates_per_answer
        self.noise_scale = cfg.noise_scale
        self.max_particle_elements = cfg.max_particle_elements
        for name in ("answer_initial", "latent_initial"):
            initial = GuidedParticlesState.new_initial_buffer(
                width, cfg.initialization_standard_deviation
            )
            self.register_buffer(name, initial)
        self.guide = RecurrentProjection(cfg.guide_config, width, 1)
        self.search = ParticleSearch(cfg)

    def initialize_recurrent_state(
        self, state: LayerState, include_caller_loss: bool = True
    ) -> GuidedParticlesState:
        hidden = state.hidden
        axis = self._batch_axis(hidden)
        first = hidden.movedim(axis, 0)
        layout = RecurrentSequenceLayout(replace(state, hidden=first))
        validator = cast(type[GuidedParticlesValidator], self.VALIDATOR)
        validator.validate_inference(
            self,
            state,
            layout.requires_prefixes(False),
            self.particle_count,
            self.max_particle_elements,
        )
        padding = layout.token_padding_mask()
        shape = (first.size(0), self.particle_count, *first.shape[1:])
        answers = self.answer_initial.to(hidden).expand(shape)
        latents = self.latent_initial.to(hidden).expand(shape)
        if padding is not None:
            mask = padding.unsqueeze(1).unsqueeze(-1)
            answers = answers.masked_fill(mask, 0)
            latents = latents.masked_fill(mask, 0)
            padding = padding.movedim(0, axis)
        log_weights = hidden.new_full(
            shape[:2],
            -math.log(self.particle_count),
            dtype=torch.promote_types(hidden.dtype, torch.float32),
        )
        context = state
        if isinstance(state, GuidedParticlesLayerState):
            context = replace(state, population=None, decision=None)
        return GuidedParticlesState(
            fixed_input=hidden,
            context_state=context,
            hidden=answers[:, 0].movedim(0, axis),
            loss=state.loss if include_caller_loss else None,
            transition_index=0,
            population=ParticlePopulation(answers, latents, log_weights),
            decision=None,
            padding=padding,
        )

    def _perturb(self, values: Tensor, state: GuidedParticlesState) -> Tensor:
        if self.noise_scale:
            values = values + self.noise_scale * torch.randn_like(values)
        cast(type[GuidedParticlesValidator], self.VALIDATOR).validate_proposal(
            state.fixed_input, values
        )
        if state.padding is not None:
            values = values.masked_fill(state.padding.unsqueeze(-1), 0)
        return values

    @staticmethod
    def _context(state: GuidedParticlesState, hidden: Tensor) -> LayerState:
        context = state.context_state
        if state.padding is not None:
            hidden = hidden.masked_fill(state.padding.unsqueeze(-1), 0)
        if isinstance(context, GuidedParticlesLayerState):
            return MaskedSequenceLayerState(
                hidden=hidden, key_padding_mask=context.key_padding_mask
            )
        return replace(context, hidden=hidden, loss=None, halting_state=None)

    def _propose(
        self, state: GuidedParticlesState, answer: Tensor, latent: Tensor
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        # Match the TRM split. Latent calls use the tied block, and only answer
        # calls apply the additional recurrent processing pipeline.
        loss = None
        for _ in range(self.latent_updates):
            inputs = self._context(state, state.fixed_input + answer + latent)
            with RecurrentRuntimeStateGuard.repeatable_map(self.block_model):
                output = self._run_block(inputs)
            latent = self._perturb(output.hidden, state)
            loss = LayerState.sum_losses(loss, output.loss)
        with RecurrentRuntimeStateGuard.repeatable_map(self):
            output = self.pipeline.process_recurrent_transition(
                self._context(state, answer + latent),
                run_model=self._run_block,
                recurrent_state=state,
                previous_hidden=answer,
            )
        answer = self._perturb(output.hidden, state)
        return answer, latent, LayerState.sum_losses(loss, output.loss)

    def _score(self, answer: Tensor, state: GuidedParticlesState, axis: int) -> Tensor:
        # Keep a separate graph only for explicit guide supervision. The search
        # decision itself treats the guide output as fixed evidence.
        with RecurrentRuntimeStateGuard.repeatable_map(self.guide):
            logits = self.guide(answer.detach()).squeeze(-1)
        scores = logits.to(state.population.log_weights.dtype).movedim(axis, 0)
        scores = scores.reshape(scores.size(0), -1)
        if state.padding is None:
            return scores.mean(1)
        padding = state.padding.movedim(axis, 0).reshape_as(scores)
        return scores.masked_fill(padding, 0).sum(1) / (~padding).sum(1).clamp_min(1)

    def forward(
        self,
        recurrent_state: StandardRecurrentState,
        tracks_gradients: bool,
        observe_transition: bool = True,
    ) -> GuidedParticlesState:
        state = cast(GuidedParticlesState, recurrent_state)
        axis = self._batch_axis(state.hidden)
        terminal = state.transition_index + 1 == state.transition_limit
        answers: list[Tensor] = []
        latents: list[Tensor] = []
        scores: list[Tensor] = []
        loss = state.loss
        with self._observe_model(observe_transition):
            for particle in range(self.particle_count):
                answer, latent, cost = self._propose(
                    state,
                    state.population.answers[:, particle].movedim(0, axis),
                    state.population.latents[:, particle].movedim(0, axis),
                )
                answers.append(answer.movedim(axis, 0))
                latents.append(latent.movedim(axis, 0))
                if terminal or not self.search.terminal_only:
                    scores.append(self._score(answer, state, axis))
                if cost is not None:
                    loss = LayerState.sum_losses(
                        loss,
                        LayerState.reduce_auxiliary_loss(cost) / self.particle_count,
                    )

        proposed = ParticlePopulation(
            torch.stack(answers, 1),
            torch.stack(latents, 1),
            state.population.log_weights,
        )
        guide_logits = torch.stack(scores, 1) if scores else None
        next_population, decision = self.search(
            proposed, guide_logits, terminal=terminal
        )
        rows = torch.arange(proposed.answers.size(0), device=state.hidden.device)
        winner = proposed.answers[rows, decision.winner].movedim(0, axis)
        public = replace(
            state.context_state, hidden=winner, loss=loss, halting_state=None
        )
        updated = super().update_state(
            state, public, tracks_gradients, observe_transition
        )
        return replace(
            cast(GuidedParticlesState, updated),
            population=next_population,
            decision=decision,
        )

    def finalize(self, recurrent_state: StandardRecurrentState) -> LayerState:
        result = super().finalize(recurrent_state)
        if isinstance(result, GuidedParticlesLayerState):
            state = cast(GuidedParticlesState, recurrent_state)
            result.population = state.population.detach()
            result.decision = state.decision
        return result
