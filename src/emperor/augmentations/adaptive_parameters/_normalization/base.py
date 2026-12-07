from math import expm1, log

import torch
from torch import Tensor, nn

from emperor.nn import Module

from .config import WeightNormalizationConfig
from .options import WeightNormalizationOptions, WeightNormalizationPositionOptions
from .validation import WeightNormalizationValidator
from .variants.clamp import ClampNormalization
from .variants.l2 import L2Normalization
from .variants.rms import RMSNormalization
from .variants.sigmoid import SigmoidNormalization
from .variants.soft_clamp import SoftClampNormalization
from .variants.softsign import SoftsignNormalization


class WeightNormalizationPolicy(Module):
    VALIDATOR = WeightNormalizationValidator
    _MINIMUM_SCALE = 0.1

    def __init__(
        self,
        cfg: WeightNormalizationConfig,
        overrides: WeightNormalizationConfig | None = None,
    ):
        super().__init__()
        self.cfg: WeightNormalizationConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)
        self.generator_depth = self.cfg.generator_depth
        self.normalization_option = self.cfg.normalization_option
        self.normalization_position_option = self.cfg.normalization_position_option
        self.normalization_learnable_scale_flag = (
            self.cfg.normalization_learnable_scale_flag
        )
        self.register_parameter("raw_scale", self.__initialize_raw_scale())
        self.clamp_limit = nn.Parameter(
            torch.tensor(1.0), requires_grad=self.normalization_learnable_scale_flag
        )
        self.__initialize_variants()

    def __initialize_variants(self) -> None:
        self._variants = nn.ModuleDict(
            {
                WeightNormalizationOptions.CLAMP.name: ClampNormalization(),
                WeightNormalizationOptions.L2_SCALE.name: L2Normalization(),
                WeightNormalizationOptions.SOFT_CLAMP.name: SoftClampNormalization(),
                WeightNormalizationOptions.RMS.name: RMSNormalization(),
                WeightNormalizationOptions.SIGMOID_SCALE.name: SigmoidNormalization(),
                WeightNormalizationOptions.SOFTSIGN.name: SoftsignNormalization(),
            }
        )
        self._variants.train(self.training)

    def __initialize_raw_scale(self) -> nn.Parameter | None:
        if (
            self.normalization_position_option
            is WeightNormalizationPositionOptions.AFTER_DEPTH_SUM
        ):
            return None
        initial_effective_scale = 1.0
        initial_softplus_output = initial_effective_scale - self._MINIMUM_SCALE
        exponentiated_initial_raw_scale = expm1(initial_softplus_output)
        initial_raw_scale_value = log(exponentiated_initial_raw_scale)
        initial_raw_scale_shape = (self.generator_depth,)
        initial_raw_scale_tensor = torch.full(
            initial_raw_scale_shape, initial_raw_scale_value
        )
        return nn.Parameter(
            initial_raw_scale_tensor,
            requires_grad=self.normalization_learnable_scale_flag,
        )

    @property
    def scale(self) -> Tensor | None:
        if self.raw_scale is None:
            return None
        return self.__calculate_scale()

    def normalize_before_outer_product(self, vectors: Tensor) -> Tensor:
        self.VALIDATOR.validate_normalization_position_option(
            self.normalization_position_option
        )
        if (
            self.normalization_position_option
            is WeightNormalizationPositionOptions.BEFORE_OUTER_PRODUCT
        ):
            return self(vectors)
        return vectors

    def normalize_after_outer_product(self, outer_product: Tensor) -> Tensor:
        self.VALIDATOR.validate_normalization_position_option(
            self.normalization_position_option
        )
        if (
            self.normalization_position_option
            is WeightNormalizationPositionOptions.AFTER_OUTER_PRODUCT
        ):
            return self(outer_product)
        return outer_product

    def normalize_after_depth_sum(self, summed_weights: Tensor) -> Tensor:
        self.VALIDATOR.validate_normalization_position_option(
            self.normalization_position_option
        )
        if (
            self.normalization_position_option
            is WeightNormalizationPositionOptions.AFTER_DEPTH_SUM
        ):
            return self(summed_weights)
        return summed_weights

    def forward(self, vectors: Tensor) -> Tensor:
        self.VALIDATOR.validate_forward_options(self)
        option = self.normalization_option
        if option is WeightNormalizationOptions.DISABLED:
            return vectors
        variant = self._variants[option.name]
        normalized_vectors = variant(vectors, self.clamp_limit)
        if option in (
            WeightNormalizationOptions.CLAMP,
            WeightNormalizationOptions.SOFT_CLAMP,
        ) or (
            self.normalization_position_option
            is WeightNormalizationPositionOptions.AFTER_DEPTH_SUM
        ):
            return normalized_vectors
        return normalized_vectors * self.__scale_for_depths(vectors)

    def __calculate_scale(self) -> Tensor:
        return self._MINIMUM_SCALE + torch.nn.functional.softplus(self.raw_scale)

    def __scale_for_depths(self, vectors: Tensor) -> Tensor:
        depth_axis = 1
        if vectors.ndim == 2:
            depth_axis = 0
        self.VALIDATOR.validate_depth_axis(vectors, self.generator_depth, depth_axis)
        broadcast_shape = [1] * vectors.ndim
        broadcast_shape[depth_axis] = self.generator_depth
        effective_scales = self.__calculate_scale().to(dtype=vectors.dtype)
        return effective_scales.reshape(broadcast_shape)
