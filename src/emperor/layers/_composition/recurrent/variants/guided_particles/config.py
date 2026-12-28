from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import (
    RecurrentDefaults,
    RecurrentLayerConfig,
)


@dataclass
class GuidedParticlesRecurrentConfig(RecurrentLayerConfig):
    particle_count: int | None = optional_field(
        "Number of inference trajectories per problem. Requires eval()."
    )
    latent_updates_per_answer: int | None = optional_field(
        "Latent revisions before each proposed answer."
    )
    initialization_standard_deviation: float | None = optional_field(
        "Scale of the fixed initial answer and latent buffers."
    )
    noise_scale: float | None = optional_field(
        "Independent Gaussian noise after every latent and answer proposal."
    )
    guide_config: ConfigBase | None = optional_field(
        "Independent D-to-one logit projection. Supply trained weights for meaningful ranking."
    )
    guide_strength: float | None = optional_field(
        "Nonnegative multiplier on log correctness probabilities."
    )
    resampling_threshold: float | None = optional_field(
        "Resample below this fraction of the full particle count. Zero disables resampling."
    )
    terminal_only_flag: bool | None = optional_field(
        "Rank only by the last score and skip online resampling."
    )
    max_proposal_calls: int | None = optional_field(
        "Maximum shared block calls across all particles and rounds."
    )
    max_particle_elements: int | None = optional_field(
        "Maximum combined answer and latent elements in one population."
    )

    DEFAULTS = RecurrentDefaults(
        particle_count=4,
        latent_updates_per_answer=2,
        initialization_standard_deviation=1.0,
        noise_scale=0.3,
        guide_strength=0.25,
        resampling_threshold=0.3,
        terminal_only_flag=False,
        max_proposal_calls=16_384,
        max_particle_elements=67_108_864,
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.guided_particles.core import (
            GuidedParticlesRecurrent,
        )

        return GuidedParticlesRecurrent
