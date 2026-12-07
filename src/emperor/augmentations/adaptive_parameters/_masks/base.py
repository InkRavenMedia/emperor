import torch
from torch import Tensor

from emperor.augmentations.adaptive_parameters._masks.config import AxisMaskConfig
from emperor.augmentations.adaptive_parameters._masks.options import (
    MaskDimensionOptions,
)
from emperor.augmentations.adaptive_parameters._masks.validation import (
    AxisMaskValidator,
)
from emperor.layers import Layer, LayerStack, LayerStackConfig
from emperor.nn import Module


class AxisMaskAbstract(Module):
    VALIDATOR = AxisMaskValidator

    def __init__(self, cfg: AxisMaskConfig, overrides: AxisMaskConfig | None = None):
        super().__init__()
        self.cfg: AxisMaskConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)
        self.input_dim: int = self.cfg.input_dim
        self.output_dim: int = self.cfg.output_dim
        self.mask_threshold: float = self.cfg.mask_threshold
        self.mask_surrogate_scale: float = self.cfg.mask_surrogate_scale
        self.mask_floor: float = self.cfg.mask_floor
        self.model_config: LayerStackConfig = self.cfg.model_config

    def _init_model(self, output_dim: int) -> "Layer | LayerStack":
        overrides = LayerStackConfig(
            input_dim=self.input_dim,
            output_dim=output_dim,
        )
        generator_model = self.model_config.build(overrides)
        self.VALIDATOR.validate_generator_model(generator_model)
        return generator_model

    def _target_axis_count(self, axis: MaskDimensionOptions | None) -> int:
        if axis == MaskDimensionOptions.ROW:
            return self.input_dim
        return self.output_dim

    @staticmethod
    def _target_axis_broadcast_dim(axis: MaskDimensionOptions | None) -> int:
        if axis == MaskDimensionOptions.COLUMN:
            return -2
        return -1

    def _compute_generator_soft_values(self, logits: Tensor) -> Tensor:
        mask_logits = Layer.forward_hidden(self.model, logits)
        return torch.sigmoid(mask_logits)

    def _compute_hard_mask(self, scores: Tensor) -> Tensor:
        return (scores >= self.mask_threshold).to(dtype=scores.dtype)

    def _compute_soft_mask(self, scores: Tensor) -> Tensor:
        if self.mask_surrogate_scale == 0.0:
            return scores.clamp(0.0, 1.0)
        surrogate_scale = self._saturate_scalar_to_dtype(
            self.mask_surrogate_scale, scores, strictly_positive=False
        )
        return torch.sigmoid(surrogate_scale * (scores - self.mask_threshold))

    @staticmethod
    def _saturate_scalar_to_dtype(
        value: float,
        reference: Tensor,
        *,
        strictly_positive: bool,
    ) -> Tensor:
        reference_dtype_limits = torch.finfo(reference.dtype)
        upper_saturation_bound = reference_dtype_limits.max
        lower_saturation_bound = 0.0
        if strictly_positive:
            lower_saturation_bound = 1.0 / upper_saturation_bound
        dtype_aligned_scalar = reference.new_tensor(value)
        saturated_scalar = dtype_aligned_scalar.clamp(
            min=lower_saturation_bound, max=upper_saturation_bound
        )
        return saturated_scalar

    def _apply_hybrid_mask(
        self,
        weight_params: Tensor,
        hard_mask: Tensor,
        soft_mask: Tensor,
        *,
        axis_broadcast_dim: int = -1,
    ) -> Tensor:
        mask_floor = hard_mask.new_tensor(self.mask_floor)
        adjusted_hard_mask = (mask_floor + (1.0 - mask_floor) * hard_mask).clamp(
            min=mask_floor, max=1.0
        )
        final_mask = adjusted_hard_mask * soft_mask
        if weight_params.dim() == 2:
            weight_params = weight_params.unsqueeze(dim=0)
        if final_mask.dim() == 3 and weight_params.dim() == 3:
            return weight_params * final_mask
        return weight_params * final_mask.unsqueeze(axis_broadcast_dim)
