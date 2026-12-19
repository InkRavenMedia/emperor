from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor

from emperor._validation import ConfigurationVisit, RecurrentSlotLayout
from emperor.augmentations.adaptive_parameters._biases.config import (
    GeneratorDynamicBiasConfig,
)
from emperor.augmentations.adaptive_parameters._config import (
    AdaptiveLinearLayerConfig,
    AdaptiveParameterAugmentationConfig,
)
from emperor.augmentations.adaptive_parameters._decay.config import (
    ExponentialDecayConfig,
    LinearDecayConfig,
    MultiplicativeDecayConfig,
)
from emperor.augmentations.adaptive_parameters._grouping.config import (
    MeanGroupingConfig,
)
from emperor.augmentations.adaptive_parameters._validation import (
    AdaptiveLinearValidator,
)
from emperor.augmentations.adaptive_parameters._weights.config import (
    MatrixWeightsMixtureConfig,
)
from emperor.linears import LinearAbstract, LinearLayerConfig

if TYPE_CHECKING:
    from emperor.augmentations.adaptive_parameters._augmentation import (
        AdaptiveParameterAugmentation,
    )


class AdaptiveLinearLayer(LinearAbstract):
    VALIDATOR = AdaptiveLinearValidator
    weight_params: Tensor
    bias_params: Tensor | None

    def __init__(
        self,
        cfg: AdaptiveLinearLayerConfig,
        overrides: AdaptiveLinearLayerConfig | None = None,
    ):
        super().__init__(cfg, overrides)
        resolved = cast(AdaptiveLinearLayerConfig, self.cfg)
        self.adaptive_cfg = cast(
            AdaptiveParameterAugmentationConfig, resolved.adaptive_augmentation_config
        )
        self.diagonal_config = self.adaptive_cfg.diagonal_config
        self.weight_config = self.adaptive_cfg.weight_config
        self.bias_config = self.adaptive_cfg.bias_config
        self.mask_config = self.adaptive_cfg.mask_config
        self.has_adaptive_augmentation: bool = self.__has_adaptive_augmentation()
        self.adaptive_behaviour = self.__build_adaptive_augmentation()

    def __has_adaptive_augmentation(self) -> bool:
        return any(
            config is not None
            for config in (
                self.diagonal_config,
                self.weight_config,
                self.bias_config,
                self.mask_config,
            )
        )

    def __build_adaptive_augmentation(self) -> AdaptiveParameterAugmentation | None:
        if not self.has_adaptive_augmentation:
            return None

        overrides = AdaptiveParameterAugmentationConfig(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
        )
        return cast("AdaptiveParameterAugmentation", self.adaptive_cfg.build(overrides))

    @property
    def supports_batched_scoring(self) -> bool:
        return self.supports_batched_generation(shared=False)

    def supports_batched_generation(self, *, shared: bool) -> bool:
        """Can independent calls be batched using one decay factor per image?"""
        from emperor.layers import (
            AdditiveResidualConfig,
            LayerConfig,
            LayerStackConfig,
            WeightedResidualConfig,
        )

        row_local = (
            AdaptiveParameterAugmentationConfig,
            MatrixWeightsMixtureConfig,
            GeneratorDynamicBiasConfig,
            ExponentialDecayConfig,
            LinearDecayConfig,
            MultiplicativeDecayConfig,
            LayerStackConfig,
            LayerConfig,
            LinearLayerConfig,
            AdditiveResidualConfig,
            WeightedResidualConfig,
        )
        if (
            type(self) is not AdaptiveLinearLayer
            or type(self.cfg) is not AdaptiveLinearLayerConfig
        ):
            return False
        for visit in ConfigurationVisit.walk(
            self.cfg.adaptive_augmentation_config, "scorer"
        ):
            config = visit.config
            if (
                shared
                and type(config) is MeanGroupingConfig
                and config is self.adaptive_cfg.grouping_config
                and config.group_count == 1
            ):
                continue
            if type(config) not in row_local:
                return False
            if isinstance(config, LayerConfig) and config.dropout_probability:
                return False
            if isinstance(config, WeightedResidualConfig) and config.model_config:
                return False
        return True

    def forward(
        self,
        X: Tensor,
    ) -> Tensor:
        if self.__is_batched_recurrent_input(X):
            return self.__transform_batched_recurrent_input(X)
        return self.__transform_rows(X)

    def __is_batched_recurrent_input(self, X: object) -> bool:
        return (
            isinstance(X, Tensor)
            and X.ndim > 2
            and RecurrentSlotLayout.current_length() is not None
        )

    def __transform_batched_recurrent_input(self, X: Tensor) -> Tensor:
        input_feature_dim = X.size(-1)
        input_rows = X.reshape(-1, input_feature_dim)
        output_rows = self.__transform_rows(input_rows)
        output_shape = (*X.shape[:-1], self.output_dim)
        return output_rows.reshape(*output_shape)

    def __transform_rows(self, X: Tensor) -> Tensor:
        self.VALIDATOR.validate_input_is_2d(X)
        if not self.has_adaptive_augmentation:
            return self._compute_affine_transformation_callback(
                self.weight_params, self.bias_params, X
            )
        assert self.adaptive_behaviour is not None
        return self.adaptive_behaviour(
            self._compute_affine_transformation_callback,
            self.weight_params,
            self.bias_params,
            X,
        )

    def get_auxiliary_loss(self) -> Tensor | None:
        if self.adaptive_behaviour is None:
            return None
        return self.adaptive_behaviour.get_auxiliary_loss()

    def _compute_affine_transformation_callback(
        self, weights: Tensor, bias: Tensor | None, X: Tensor
    ) -> Tensor:
        output = self.__compute_linear_transformation(X, weights)
        return self.__add_bias_parameters(output, bias)

    def __compute_linear_transformation(self, X: Tensor, weights: Tensor) -> Tensor:
        if weights.dim() == 3:
            self.VALIDATOR.validate_weight_context_count(X, weights)
            if X.dim() == 3:
                return torch.bmm(X, weights)
            return torch.einsum("ij,ijk->ik", X, weights)
        return torch.matmul(X, weights)

    def __add_bias_parameters(
        self, X: Tensor, bias_params: Tensor | None = None
    ) -> Tensor:
        if bias_params is not None:
            prepared_bias = self.__prepare_bias_parameters(X, bias_params)
            return X + prepared_bias
        return X

    def __prepare_bias_parameters(
        self,
        X: Tensor,
        bias_params: Tensor,
    ) -> Tensor:
        if bias_params.dim() != 2:
            return bias_params
        self.VALIDATOR.validate_bias_context_count(X, bias_params)
        if X.dim() == 3:
            return bias_params.unsqueeze(1)
        return bias_params
