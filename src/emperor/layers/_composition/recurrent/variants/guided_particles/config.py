from dataclasses import dataclass, field

from emperor.config import ConfigBase, optional_field
from emperor.layers._composition.recurrent.config import RecurrentLayerConfig


@dataclass
class GuidedParticlesRecurrentConfig(RecurrentLayerConfig):
    """Evaluation-only guided search over stochastic TRM-style trajectories."""

    particle_count: int = field(
        default=4,
        metadata={
            "help": "Number of inference trajectories per problem. Requires eval()."
        },
    )
    latent_updates_per_answer: int = field(
        default=2, metadata={"help": "Latent revisions before each proposed answer."}
    )
    initialization_standard_deviation: float = field(
        default=1.0,
        metadata={"help": "Scale of the fixed initial answer and latent buffers."},
    )
    noise_scale: float = field(
        default=0.3,
        metadata={
            "help": "Independent Gaussian noise after every latent and answer proposal."
        },
    )
    guide_config: ConfigBase | None = optional_field(
        "Independent D-to-one logit projection. Supply trained weights for meaningful ranking."
    )
    guide_strength: float = field(
        default=0.25,
        metadata={"help": "Nonnegative multiplier on log correctness probabilities."},
    )
    resampling_threshold: float = field(
        default=0.3,
        metadata={
            "help": "Resample below this fraction of the full particle count. Zero disables resampling."
        },
    )
    terminal_only_flag: bool = field(
        default=False,
        metadata={"help": "Rank only by the last score and skip online resampling."},
    )
    max_proposal_calls: int = field(
        default=16_384,
        metadata={
            "help": "Maximum shared block calls across all particles and rounds."
        },
    )
    max_particle_elements: int = field(
        default=67_108_864,
        metadata={
            "help": "Maximum combined answer and latent elements in one population."
        },
    )

    def _registry_owner(self) -> type:
        from emperor.layers._composition.recurrent.variants.guided_particles.core import (
            GuidedParticlesRecurrent,
        )

        return GuidedParticlesRecurrent
