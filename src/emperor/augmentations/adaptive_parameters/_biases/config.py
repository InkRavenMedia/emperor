from dataclasses import dataclass
from typing import TYPE_CHECKING

from emperor.augmentations.adaptive_parameters._biases.validation import (
    DynamicBiasValidator,
)
from emperor.augmentations.adaptive_parameters._decay.config import DecayConfig
from emperor.augmentations.adaptive_parameters._options import (
    BankExpansionFactorOptions,
)
from emperor.config import ConfigBase, optional_field
from emperor.layers import ActivationOptions

if TYPE_CHECKING:
    from emperor.layers import LayerStackConfig


@dataclass
class DynamicBiasConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")
    model_config: "LayerStackConfig | None" = optional_field(
        "Internal generator network config."
    )
    decay_config: DecayConfig | None = optional_field(
        "Optional decay config for the base parameter."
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
    VALIDATOR = DynamicBiasValidator

    gate_activation: ActivationOptions | None = optional_field(
        "Activation applied to the generated bias offset."
    )

    def __post_init__(self) -> None:
        self.VALIDATOR.validate_gate_activation(self.gate_activation)
        super().__post_init__()

    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._biases.variants.additive import (
            AdditiveDynamicBias,
        )

        return AdditiveDynamicBias


@dataclass
class MultiplicativeDynamicBiasConfig(DynamicBiasConfig):
    gate_activation: ActivationOptions | None = optional_field(
        "Activation applied to the generated bias scale."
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

    def _registry_owner(self) -> type:
        from .variants.matrix_mixture import MatrixBiasMixture

        return MatrixBiasMixture
