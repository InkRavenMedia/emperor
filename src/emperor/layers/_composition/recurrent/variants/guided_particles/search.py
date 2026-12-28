from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch.nn.functional import logsigmoid

from emperor.layers._composition.recurrent.validation.guided_particles import (
    GuidedParticlesValidator,
)
from emperor.layers._composition.recurrent.variants.guided_particles.state import (
    ParticleDecision,
    ParticlePopulation,
)
from emperor.nn import Module

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.layers._composition.recurrent.variants.guided_particles.config import (
        GuidedParticlesRecurrentConfig,
    )


class ParticleSearch(Module):
    """Update posterior mass and copy a complete, per-example cloud of parents."""

    VALIDATOR = GuidedParticlesValidator

    def __init__(self, cfg: GuidedParticlesRecurrentConfig) -> None:
        super().__init__()
        self.guide_strength = cfg.guide_strength
        self.threshold = cfg.resampling_threshold
        self.terminal_only = cfg.terminal_only_flag
        self.can_resample = (
            not self.terminal_only
            and self.threshold > 1 / cfg.particle_count
            and self.guide_strength > 0
            and cfg.noise_scale > 0
        )

    @staticmethod
    def _systematic(weights: Tensor, selected: Tensor, eligible: bool) -> Tensor:
        batch, count = weights.shape
        identity = torch.arange(count, device=weights.device).expand(batch, -1)
        if not eligible:
            return identity
        # Reserve one offset per problem on each eligible round. Skipping the
        # draw based on a different row's ESS would shift future proposal noise.
        offset = torch.rand((batch, 1), device=weights.device, dtype=weights.dtype)
        grid = (identity + offset) / count
        parents = torch.searchsorted(weights.cumsum(1), grid, right=True).clamp_max(
            count - 1
        )
        return torch.where(selected.unsqueeze(-1), parents, identity)

    def forward(
        self,
        proposals: ParticlePopulation,
        guide_logits: Tensor | None,
        *,
        terminal: bool,
    ) -> tuple[ParticlePopulation, ParticleDecision]:
        log_weights = proposals.log_weights
        count = log_weights.size(1)
        if guide_logits is not None:
            evidence = logsigmoid(guide_logits.detach().to(log_weights.dtype))
            log_weights = log_weights + self.guide_strength * evidence
            self.VALIDATOR.validate_scores(log_weights)
            log_weights = log_weights.log_softmax(1)
        weights = log_weights.exp()
        # Centered ESS is exactly one for equal scores, including populations
        # for which exp(-log(count)) cannot be represented exactly.
        centered = weights - weights.mean(1, keepdim=True)
        relative = (1 + centered.square().sum(1) * count).reciprocal()
        eligible = self.can_resample and not terminal
        selected = (
            torch.zeros_like(relative, dtype=torch.bool)
            if not eligible
            else relative < self.threshold
        )
        parents = self._systematic(weights, selected, eligible)
        decision = ParticleDecision(
            weights=weights,
            relative_ess=relative,
            resampled=selected,
            ancestors=parents,
            winner=log_weights.argmax(1),
            guide_logits=guide_logits,
        )
        answers = proposals.answers
        latents = proposals.latents
        if selected.any():
            rows = torch.arange(weights.size(0), device=weights.device).unsqueeze(1)
            answers = answers[rows, parents]
            latents = latents[rows, parents]
            log_weights = log_weights.masked_fill(
                selected.unsqueeze(1), -math.log(count)
            )
        return ParticlePopulation(answers, latents, log_weights), decision
