from dataclasses import dataclass
from typing import TYPE_CHECKING

from emperor.augmentations.adaptive_parameters._decay.config import DecayConfig
from emperor.augmentations.adaptive_parameters._options import (
    BankExpansionFactorOptions,
    LowRankFactorSourceOptions,
    WeightNormalizationOptions,
    WeightNormalizationPositionOptions,
)
from emperor.config import ConfigBase, optional_field

if TYPE_CHECKING:
    from emperor.layers import LayerStackConfig


@dataclass
class WeightNormalizationConfig(ConfigBase):
    generator_depth: int | None = optional_field(
        "Required positive generator depth; scales are per depth before the depth sum."
    )
    normalization_option: WeightNormalizationOptions | None = optional_field(
        "Required enabled weight normalization method; DISABLED is invalid."
    )
    normalization_position_option: WeightNormalizationPositionOptions | None = (
        optional_field("Required normalization position, including explicit DISABLED.")
    )
    normalization_learnable_scale_flag: bool | None = optional_field(
        "Required boolean controlling normalization scales and clamp limits; "
        "must be False for AFTER_DEPTH_SUM."
    )

    def _registry_owner(self) -> type:
        from .normalization import WeightNormalizationPolicy

        return WeightNormalizationPolicy


@dataclass
class DynamicWeightConfig(ConfigBase):
    input_dim: int | None = optional_field("Input feature dimension.")
    output_dim: int | None = optional_field("Output feature dimension.")
    generator_depth: int | None = optional_field(
        "Positive integer generator depth for dynamic weights."
    )
    model_config: "LayerStackConfig | None" = optional_field(
        "Internal generator network config."
    )
    normalization_config: WeightNormalizationConfig | None = optional_field(
        "Optional normalization policy config; None disables weight normalization."
    )
    decay_config: DecayConfig | None = optional_field(
        "Optional decay config for the base parameter."
    )

    def _registry_owner(self) -> type:
        raise ValueError(
            "DynamicWeightConfig is abstract and has no registered "
            "DynamicWeight class; instantiate a concrete leaf config instead."
        )


@dataclass
class OuterProductDynamicWeightConfig(DynamicWeightConfig):
    share_generator_flag: bool | None = optional_field(
        "Required boolean. True shares one generator and requires square weights. "
        "False uses two independent generators."
    )

    def _registry_owner(self) -> type:
        from .variants.outer_product import OuterProductDynamicWeight

        return OuterProductDynamicWeight


@dataclass
class BroadcastSumDynamicWeightConfig(DynamicWeightConfig):
    share_generator_flag: bool | None = optional_field(
        "Required boolean. True shares one generator and requires square weights. "
        "False uses two independent generators."
    )

    def _registry_owner(self) -> type:
        from .variants.broadcast_sum import BroadcastSumDynamicWeight

        return BroadcastSumDynamicWeight


@dataclass
class LowRankDynamicWeightConfig(DynamicWeightConfig):
    share_generator_flag: bool | None = optional_field(
        "Required boolean. True uses one generator for both factors and requires "
        "square weights. False configures the factors independently."
    )

    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._weights.variants.low_rank import (
            LowRankDynamicWeight,
        )

        return LowRankDynamicWeight


@dataclass
class DiagonallyModulatedLowRankDynamicWeightConfig(LowRankDynamicWeightConfig):
    input_factor_source: LowRankFactorSourceOptions | None = optional_field(
        "Source of U rank components. None selects GENERATED."
    )
    output_factor_source: LowRankFactorSourceOptions | None = optional_field(
        "Source of V rank components. None selects GENERATED."
    )
    input_factor_model_config: "LayerStackConfig | None" = optional_field(
        "Generator config for U or the shared generator. Invalid for SHARED_PARAMETER."
    )
    output_factor_model_config: "LayerStackConfig | None" = optional_field(
        "Generator config for V or the shared generator. Invalid for SHARED_PARAMETER."
    )
    coefficient_model_config: "LayerStackConfig | None" = optional_field(
        "Rank coefficient trunk; None inherits model_config."
    )

    def _registry_owner(self) -> type:
        from .variants.diagonally_modulated_low_rank import (
            DiagonallyModulatedLowRankDynamicWeight,
        )

        return DiagonallyModulatedLowRankDynamicWeight


@dataclass
class HypernetworkDynamicWeightConfig(DynamicWeightConfig):
    def _registry_owner(self) -> type:
        from emperor.augmentations.adaptive_parameters._weights.variants.hypernetwork import (
            HypernetworkDynamicWeight,
        )

        return HypernetworkDynamicWeight


@dataclass
class LayeredWeightedBankDynamicWeightConfig(DynamicWeightConfig):
    bank_expansion_factor: BankExpansionFactorOptions | None = optional_field(
        "Weight bank expansion factor."
    )

    def _registry_owner(self) -> type:
        from .variants.layered_weighted_bank import (
            LayeredWeightedBankDynamicWeight,
        )

        return LayeredWeightedBankDynamicWeight


@dataclass
class SoftWeightedBankDynamicWeightConfig(DynamicWeightConfig):
    bank_expansion_factor: BankExpansionFactorOptions | None = optional_field(
        "Weight bank expansion factor."
    )

    def _registry_owner(self) -> type:
        from .variants.soft_weighted_bank import (
            SoftWeightedBankDynamicWeight,
        )

        return SoftWeightedBankDynamicWeight


@dataclass
class MatrixWeightsMixtureConfig(DynamicWeightConfig):
    num_experts: int | None = optional_field(
        "Number of complete weight matrices mixed by softmax for each context."
    )

    def _registry_owner(self) -> type:
        from .variants.matrix_mixture import MatrixWeightsMixture

        return MatrixWeightsMixture
