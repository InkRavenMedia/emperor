import copy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from emperor.config import ConfigBase, optional_field
from emperor.sampler._balancing.variants.decay import DecayBalanceConfig
from emperor.sampler._balancing.variants.exact import ExactBalanceConfig
from emperor.sampler._balancing.variants.gated import GatedBalanceConfig
from emperor.sampler._balancing.variants.histogram import HistogramBalanceConfig
from emperor.sampler._balancing.variants.integral import IntegralBalanceConfig
from emperor.sampler._balancing.variants.sign import SignBalanceConfig
from emperor.sampler._selection.price import PriceSelectionConfig
from emperor.sampler._selection.sinkhorn import SinkhornSelectionConfig

SelectionConfig = PriceSelectionConfig | SinkhornSelectionConfig
BalanceConfig = (
    SignBalanceConfig
    | ExactBalanceConfig
    | HistogramBalanceConfig
    | DecayBalanceConfig
    | GatedBalanceConfig
    | IntegralBalanceConfig
)

if TYPE_CHECKING:
    from emperor.sampler._sampler import SamplerModel


@dataclass
class RouterConfig(ConfigBase):
    input_dim: int | None = optional_field("Router input feature dimension.")
    num_experts: int | None = optional_field(
        "Number of experts; default logit width before noise expansion."
    )
    noisy_topk_flag: bool | None = optional_field(
        "When True, the router emits an additional noise scale per expert."
    )
    model_config: "ConfigBase | None" = optional_field(
        "Internal router network config."
    )
    output_dim: int | None = optional_field(
        "Explicit logit width; defaults to num_experts, doubled for noisy top-k."
    )

    def _registry_owner(self) -> type:
        from emperor.sampler._router import RouterModel

        return RouterModel

    def model_dimension_overrides(self, input_dim: int | None = None) -> ConfigBase:
        """Resolve the same effective network dimensions for preflight and build."""
        from emperor.layers import LayerStackConfig

        output_dim = self.output_dim
        if output_dim is None:
            output_dim = self.num_experts * (2 if self.noisy_topk_flag else 1)
        template = self.model_config
        projection_type = (
            type(template)
            if template is not None
            and hasattr(template, "input_dim")
            and hasattr(template, "output_dim")
            else LayerStackConfig
        )
        return projection_type(
            input_dim=self.input_dim if input_dim is None else input_dim,
            output_dim=output_dim,
        )


@dataclass
class BranchRouterConfig(RouterConfig):
    def _registry_owner(self) -> type:
        from emperor.sampler._routers.branch import BranchRouter

        return BranchRouter

    def model_dimension_overrides(self, input_dim: int | None = None) -> ConfigBase:
        dimensions = super().model_dimension_overrides(input_dim)
        if self.num_experts is None or self.num_experts < 2:
            raise ValueError("BRANCH requires at least two destinations.")
        dimensions.output_dim = (1 << (self.num_experts - 1).bit_length()) - 1
        return dimensions


@dataclass
class CentroidRouterConfig(RouterConfig):
    retention: float = 0.99
    gain: float = 0.001

    def _registry_owner(self) -> type:
        from emperor.sampler._routers.centroid import CentroidRouter

        return CentroidRouter


@dataclass
class SamplerConfig(ConfigBase):
    top_k: int | None = optional_field("Number of top probabilities to select.")
    threshold: float | None = optional_field(
        "Probability threshold for skip-mask updates."
    )
    filter_above_threshold: bool | None = optional_field(
        "Whether probabilities above threshold update the skip mask."
    )
    num_topk_samples: int | None = optional_field("Number of top-k entries to sample.")
    normalize_probabilities_flag: bool | None = optional_field(
        "Normalize selected probabilities to sum to one."
    )
    noisy_topk_flag: bool | None = optional_field(
        "Whether logits include noisy top-k scales."
    )
    num_experts: int | None = optional_field("Number of experts in the distribution.")
    coefficient_of_variation_loss_weight: float | None = optional_field(
        "CV loss weight."
    )
    switch_loss_weight: float | None = optional_field("Switch loss weight.")
    zero_centred_loss_weight: float | None = optional_field("Zero-centred loss weight.")
    mutual_information_loss_weight: float | None = optional_field(
        "Mutual information loss weight."
    )
    router_config: "RouterConfig | None" = optional_field(
        "Optional router configuration managed by SamplerModel."
    )

    selection_config: SelectionConfig | None = field(
        default=None, repr=False, metadata={"help": "Optional batch selection rule."}
    )

    balancing_config: BalanceConfig | None = field(
        default=None,
        repr=False,
        metadata={"help": "Optional score-space ranking controller."},
    )

    @property
    def couples_rows(self) -> bool:
        return self.selection_config is not None or isinstance(
            self.router_config, BranchRouterConfig
        )

    @property
    def has_routing_policy(self) -> bool:
        return (
            self.selection_config is not None
            or self.balancing_config is not None
            or isinstance(
                self.router_config, (BranchRouterConfig, CentroidRouterConfig)
            )
        )

    def _registry_owner(self) -> type:
        from emperor.sampler._sampler import SamplerModel

        return SamplerModel

    def build_with_router_input_dim(self, input_dim: int) -> "SamplerModel":
        router_input_dimension_override = RouterConfig(input_dim=input_dim)
        router_config_with_input_dimension = self.__override_router_config(
            router_input_dimension_override
        )
        return self.build(
            SamplerConfig(router_config=router_config_with_input_dimension)
        )

    def validate_for_router_input_dim(self, input_dim: int | None = None) -> None:
        """Validate this config for an optional effective router input dimension."""

        sampler_owner = self._registry_owner()
        sampler_owner.VALIDATOR.validate_config(self, router_input_dim=input_dim)

    def required_logit_width(self) -> int:
        """Return the expert-logit width, including configured noise scales."""
        return self.num_experts * (2 if self.noisy_topk_flag else 1)

    def __override_router_config(
        self,
        router_config_overrides: "RouterConfig",
    ) -> "RouterConfig":
        if self.router_config is None:
            raise ValueError(
                "SamplerConfig.router_config must be set before overriding."
            )
        overridden_router_config = copy.deepcopy(self.router_config)
        for router_field_name in router_config_overrides.__dataclass_fields__:
            router_override_value = getattr(
                router_config_overrides,
                router_field_name,
            )
            if router_override_value is None:
                continue
            setattr(
                overridden_router_config,
                router_field_name,
                router_override_value,
            )
        return overridden_router_config
