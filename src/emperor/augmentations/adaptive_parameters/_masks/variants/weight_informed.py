from typing import cast

from torch import Tensor

from emperor.augmentations.adaptive_parameters._masks.base import AxisMaskAbstract
from emperor.augmentations.adaptive_parameters._masks.config import (
    WeightInformedScoreAxisMaskConfig,
)
from emperor.augmentations.adaptive_parameters._masks.options import (
    MaskDimensionOptions,
)


class WeightInformedScoreAxisMask(AxisMaskAbstract):
    def __init__(
        self,
        cfg: WeightInformedScoreAxisMaskConfig,
        overrides: WeightInformedScoreAxisMaskConfig | None = None,
    ):
        super().__init__(cfg, overrides)
        resolved_config = cast(WeightInformedScoreAxisMaskConfig, self.cfg)
        self.mask_dimension_option = resolved_config.mask_dimension_option
        self.model = self.__init_mask_model()

    def __init_mask_model(self):
        if self.mask_dimension_option == MaskDimensionOptions.COLUMN:
            source_axis_count = self.input_dim
            return self._init_model(source_axis_count)
        source_axis_count = self.output_dim
        return self._init_model(source_axis_count)

    def forward(
        self,
        weight_params: Tensor,
        logits: Tensor,
    ) -> Tensor:
        source_axis_soft_mask = self._compute_generator_soft_values(logits)
        axis_scores = self.__compute_masked_weight_scores(
            weight_params, source_axis_soft_mask
        )
        hard_mask = self._compute_hard_mask(axis_scores)
        soft_mask = self._compute_soft_mask(axis_scores)
        axis_broadcast_dim = self._target_axis_broadcast_dim(self.mask_dimension_option)
        return self._apply_hybrid_mask(
            weight_params,
            hard_mask,
            soft_mask,
            axis_broadcast_dim=axis_broadcast_dim,
        )

    def __compute_masked_weight_scores(
        self, weight_params: Tensor, source_axis_soft_mask: Tensor
    ) -> Tensor:
        source_broadcast_dim, score_dim = self.__masked_weight_score_dims()
        masked_weights = weight_params * source_axis_soft_mask.unsqueeze(
            source_broadcast_dim
        )
        return masked_weights.abs().mean(dim=score_dim)

    def __masked_weight_score_dims(self) -> tuple[int, int]:
        if self.mask_dimension_option == MaskDimensionOptions.COLUMN:
            return -1, -2
        return -2, -1
