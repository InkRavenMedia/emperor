from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

from emperor.layers._composition.recurrent.variants.standard.state import (
    StandardRecurrentState,
)
from emperor.layers._state import LayerState

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class ParticlePopulation:
    """The entire mutable trajectory is the answer, latent and normalized path mass."""

    answers: Tensor
    latents: Tensor
    log_weights: Tensor

    def detach(self) -> Self:
        return replace(
            self, answers=self.answers.detach(), latents=self.latents.detach()
        )


@dataclass(frozen=True)
class ParticleDecision:
    """Posterior before selection, with parent indices in the current example."""

    weights: Tensor
    relative_ess: Tensor
    resampled: Tensor
    ancestors: Tensor
    winner: Tensor
    guide_logits: Tensor | None


@dataclass(kw_only=True)
class GuidedParticlesLayerState(LayerState):
    """Optional final search evidence. No particle state is reused across calls."""

    key_padding_mask: Tensor | None = None
    population: ParticlePopulation | None = None
    decision: ParticleDecision | None = None

    def commit_recurrent_context(self, context: LayerState) -> None:
        super().commit_recurrent_context(context)
        if isinstance(context, GuidedParticlesLayerState):
            self.population = context.population
            self.decision = context.decision


@dataclass(frozen=True, kw_only=True)
class GuidedParticlesState(StandardRecurrentState):
    population: ParticlePopulation
    decision: ParticleDecision | None
    padding: Tensor | None

    def detach(self) -> Self:
        return replace(
            super().detach(), population=self.population.detach(), decision=None
        )
