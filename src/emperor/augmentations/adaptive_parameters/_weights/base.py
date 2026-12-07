import torch
from torch import Tensor

from emperor.augmentations.adaptive_parameters._decay.base import DecayAbstract
from emperor.augmentations.adaptive_parameters._normalization.base import (
    WeightNormalizationPolicy,
)
from emperor.augmentations.adaptive_parameters._normalization.config import (
    WeightNormalizationConfig,
)
from emperor.augmentations.adaptive_parameters._weights.config import (
    DynamicWeightConfig,
    MatrixWeightsMixtureConfig,
)
from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
    DepthMappingHandlerConfig,
    DepthMappingLayerStack,
)
from emperor.augmentations.adaptive_parameters._weights.validation import (
    DynamicWeightValidator,
)
from emperor.nn import Module


class DynamicWeightAbstract(Module):
    VALIDATOR = DynamicWeightValidator

    def __init__(
        self,
        cfg: "DynamicWeightConfig",
        overrides: "DynamicWeightConfig | None" = None,
    ):
        super().__init__()
        self.cfg: DynamicWeightConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)
        self.input_dim: int = self.cfg.input_dim
        self.output_dim: int = self.cfg.output_dim
        self.normalization_config: WeightNormalizationConfig | None = (
            self.cfg.normalization_config
        )
        self._decay_policy = self.__init_decay_policy()
        self.__init_depth_and_normalization()

    def __init_decay_policy(self) -> DecayAbstract | None:
        decay_config = self.cfg.decay_config
        if decay_config is None:
            return None
        return decay_config.build()

    def __init_depth_and_normalization(self) -> None:
        if not isinstance(self.cfg, MatrixWeightsMixtureConfig):
            self.generator_depth: int = self.cfg.generator_depth
            self.normalization_policy = self.__init_normalization_policy()

    def __init_normalization_policy(self) -> WeightNormalizationPolicy | None:
        if self.normalization_config is None:
            return None
        overrides = WeightNormalizationConfig(generator_depth=self.generator_depth)
        return self.normalization_config.build(overrides)

    def _init_model(
        self, overrides: "DepthMappingHandlerConfig"
    ) -> DepthMappingLayerStack:
        return DepthMappingLayerStack(self.cfg, overrides)

    def forward(
        self,
        weight_params: Tensor,
        X: Tensor,
    ) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} must implement forward().")

    def _compute_dynamic_weights(self, outer_product: Tensor) -> Tensor:
        summed_weights = outer_product.sum(dim=1)
        if self.normalization_policy is None:
            return summed_weights
        return self.normalization_policy.normalize_after_depth_sum(summed_weights)

    def _compute_outer_product(
        self,
        input_vectors: Tensor,
        output_vectors: Tensor,
    ) -> Tensor:
        if self.normalization_policy is None:
            return self._compute_raw_outer_product(input_vectors, output_vectors)
        input_vectors = self.normalization_policy.normalize_before_outer_product(
            input_vectors
        )
        output_vectors = self.normalization_policy.normalize_before_outer_product(
            output_vectors
        )
        outer_product = self._compute_raw_outer_product(input_vectors, output_vectors)
        return self.normalization_policy.normalize_after_outer_product(outer_product)

    def _compute_raw_outer_product(
        self,
        input_vectors: Tensor,
        output_vectors: Tensor,
    ) -> Tensor:
        return torch.einsum("bki,bkj->bkij", input_vectors, output_vectors)

    def _apply_normalization_transform(
        self,
        vectors: Tensor,
    ) -> Tensor:
        if self.normalization_policy is None:
            return vectors
        return self.normalization_policy(vectors)

    def _maybe_apply_weight_decay(self, weight_params: Tensor) -> Tensor:
        if self._decay_policy is None:
            return weight_params
        return self._decay_policy(weight_params)
