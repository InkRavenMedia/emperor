from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING

from emperor.config import ConfigBase, optional_field

if TYPE_CHECKING:
    from torch import Tensor

    from emperor.embedding.absolute import (
        TextLearnedPositionalEmbeddingConfig,
        TextSinusoidalPositionalEmbeddingConfig,
    )


class ExpansionOwner(Enum):
    DISABLED = auto()
    LAYER = auto()
    RECURRENT = auto()
    NEURON = auto()


@dataclass
class ExpansionPolicy(ConfigBase):
    owner: ExpansionOwner = ExpansionOwner.LAYER
    first: int = 1
    skip: int = 0
    cutoff: int | None = None
    budget: int | None = None
    max_length: int | None = None
    fixed_count: int | None = None
    on_entry: bool = False
    allow_stop: bool = False
    exploration: float = 0.0

    @property
    def enabled(self) -> bool:
        return self.owner is not ExpansionOwner.DISABLED

    @property
    def before_layer(self) -> bool:
        return self.owner is ExpansionOwner.LAYER

    @property
    def recurrent(self) -> bool:
        return self.owner is ExpansionOwner.RECURRENT

    @property
    def before_neuron(self) -> bool:
        return self.owner is ExpansionOwner.NEURON

    def eligible(self, event: int) -> bool:
        return (
            self.owner is not ExpansionOwner.DISABLED
            and event >= self.first
            and (self.cutoff is None or event <= self.cutoff)
            and (event - self.first) % (1 + self.skip) == 0
        )

    def event_count(self, maximum: int) -> int:
        last = maximum if self.cutoff is None else min(maximum, self.cutoff)
        return (
            0
            if not self.enabled or last < self.first
            else 1 + (last - self.first) // (1 + self.skip)
        )

    def capacity(self, lengths: "Tensor", spent: "Tensor", maximum: int) -> "Tensor":
        remaining = lengths.new_full(lengths.shape, maximum)
        if self.budget is not None:
            remaining = remaining.minimum(self.budget - spent)
        if self.max_length is not None:
            remaining = remaining.minimum(self.max_length - lengths)
        return remaining.clamp_min(0)


@dataclass
class SequenceExpansionConfig(ConfigBase):
    embedding_dim: int | None = optional_field(
        "Hidden feature width; inferred by the transformer block."
    )
    max_new_tokens: int | None = optional_field(
        "Maximum request per eligible event before applying the per-example limits."
    )
    model_config: ConfigBase | None = optional_field(
        "Learned count predictor. Fixed schedules omit this model. Receives input_dim=embedding_dim "
        "and one output per count, including zero when stopping is enabled."
    )
    positional_embedding_config: "TextLearnedPositionalEmbeddingConfig | TextSinusoidalPositionalEmbeddingConfig | None" = optional_field(  # noqa: E501
        "Optional generated positions. Scheduled growth defaults to scaled sinusoids. "
        "Its embedding_dim is inferred; capacity and other options remain caller-configured."
    )

    policy: ExpansionPolicy | None = optional_field(
        "Explicit owner, event schedule and per-example capacity. Omit for legacy per-block prediction."
    )

    def _registry_owner(self) -> type:
        from emperor.transformer.sequence_expansion._model import SequenceExpansion

        return SequenceExpansion
