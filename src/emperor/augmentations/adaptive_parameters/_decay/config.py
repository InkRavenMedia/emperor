from dataclasses import dataclass

from emperor.config import ConfigBase, optional_field


@dataclass
class DecayConfig(ConfigBase):
    decay_rate: float | None = optional_field("Decay rate for the selected formula.")
    decay_warmup_batches: int | None = optional_field(
        "Warmup batches before decay starts."
    )


@dataclass
class ExponentialDecayConfig(DecayConfig):
    def _registry_owner(self) -> type:
        from .variants.exponential import ExponentialDecay

        return ExponentialDecay


@dataclass
class LinearDecayConfig(DecayConfig):
    def _registry_owner(self) -> type:
        from .variants.linear import LinearDecay

        return LinearDecay


@dataclass
class MultiplicativeDecayConfig(DecayConfig):
    def _registry_owner(self) -> type:
        from .variants.multiplicative import MultiplicativeDecay

        return MultiplicativeDecay
