from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from emperor.augmentations.adaptive_parameters._decay.options import (
    WeightDecayScheduleOptions,
)
from emperor.augmentations.adaptive_parameters._options import (
    BankExpansionFactorOptions,
)
from emperor.config import ConfigBase, optional_field
from emperor.layers import ActivationOptions

if TYPE_CHECKING:
    from emperor.layers import LayerStackConfig
    from emperor.sampler import SamplerConfig


@dataclass
class DynamicBiasConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")
    decay_schedule: WeightDecayScheduleOptions | None = optional_field(
        "Base bias decay schedule."
    )
    decay_rate: float | None = optional_field("Decay rate for the selected schedule.")
    decay_warmup_batches: int | None = optional_field(
        "Warmup batches before bias decay starts."
    )
    model_config: "LayerStackConfig | None" = optional_field(
        "Internal generator network config."
    )

    def _registry_owner(self) -> type:
        raise ValueError(
            "DynamicBiasConfig is abstract and has no registered "
            "DynamicBias class; instantiate a concrete leaf config instead."
        )


@dataclass
class AffineTransformDynamicBiasConfig(DynamicBiasConfig):
    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._biases.variants.affine import (
            AffineTransformDynamicBias,
        )

        return AffineTransformDynamicBias


@dataclass
class AdditiveDynamicBiasConfig(DynamicBiasConfig):
    gate_activation: ActivationOptions = field(
        kw_only=True,
        metadata={"help": "Activation applied to the generated bias offset."},
    )

    def __post_init__(self) -> None:
        if not isinstance(self.gate_activation, ActivationOptions):
            raise TypeError("gate_activation must be ActivationOptions.")
        super().__post_init__()

    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._biases.variants.additive import (
            AdditiveDynamicBias,
        )

        return AdditiveDynamicBias


@dataclass
class MultiplicativeDynamicBiasConfig(DynamicBiasConfig):
    gate_activation: ActivationOptions = field(
        kw_only=True,
        metadata={"help": "Activation applied to the generated bias scale."},
    )

    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._biases.variants.multiplicative import (
            MultiplicativeDynamicBias,
        )

        return MultiplicativeDynamicBias


@dataclass
class GeneratorDynamicBiasConfig(DynamicBiasConfig):
    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._biases.variants.generator import (
            GeneratorDynamicBias,
        )

        return GeneratorDynamicBias


@dataclass
class WeightedBankDynamicBiasConfig(DynamicBiasConfig):
    bank_expansion_factor: BankExpansionFactorOptions | None = optional_field(
        "Bias bank expansion factor."
    )

    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._biases.variants.weighted_bank import (
            WeightedBankDynamicBias,
        )

        return WeightedBankDynamicBias


@dataclass
class MatrixBiasMixtureConfig(DynamicBiasConfig):
    num_experts: int | None = optional_field(
        "Number of complete parameter bank entries."
    )
    top_k: int | None = optional_field("Number of selected entries per context.")
    sampler_config: "SamplerConfig | None" = optional_field(
        "Required sampler and router; routing controls and loss weights must be explicit."
    )

    def _registry_owner(self) -> type:
        from .variants.matrix_mixture import MatrixBiasMixture

        return MatrixBiasMixture
