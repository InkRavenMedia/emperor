from dataclasses import dataclass
from typing import TYPE_CHECKING

from emperor.augmentations.adaptive_parameters._decay.config import DecayConfig
from emperor.augmentations.adaptive_parameters._normalization import (
    config as normalization,
)
from emperor.augmentations.adaptive_parameters._options import (
    BankExpansionFactorOptions,
)
from emperor.augmentations.adaptive_parameters._weights.options import (
    LowRankFactorSourceOptions,
)
from emperor.config import ConfigBase, optional_field

if TYPE_CHECKING:
    from emperor.layers import LayerStackConfig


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
    normalization_config: normalization.WeightNormalizationConfig | None = (
        optional_field(
            "Optional normalization policy config; None disables weight normalization."
        )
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
    factor_source: LowRankFactorSourceOptions | None = optional_field(
        "Required source for both rank factors. GENERATED uses generators. "
        "SHARED_PARAMETER learns both factors directly."
    )
    input_factor_model_config: "LayerStackConfig | None" = optional_field(
        "Generator config for U or the shared generator. Invalid for SHARED_PARAMETER."
    )
    output_factor_model_config: "LayerStackConfig | None" = optional_field(
        "Generator config for V or the shared generator. Invalid for SHARED_PARAMETER."
    )
    coefficient_model_config: "LayerStackConfig | None" = optional_field(
        "Required model config for the rank coefficients with an explicit hidden_dim."
    )

    def uses_factor_fallback(self) -> bool:
        if self.factor_source is LowRankFactorSourceOptions.SHARED_PARAMETER:
            return False
        missing_input = self.input_factor_model_config is None
        missing_output = self.output_factor_model_config is None
        if self.share_generator_flag:
            return missing_input and missing_output
        return missing_input or missing_output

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
