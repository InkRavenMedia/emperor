from typing import cast

from torch import Tensor

from emperor.augmentations.adaptive_parameters._masks.base import AxisMaskAbstract
from emperor.augmentations.adaptive_parameters._masks.config import (
    PerAxisScoreMaskConfig,
)


class PerAxisScoreMask(AxisMaskAbstract):
    def __init__(
        self,
        cfg: PerAxisScoreMaskConfig,
        overrides: PerAxisScoreMaskConfig | None = None,
    ):
        super().__init__(cfg, overrides)
        resolved_config = cast(PerAxisScoreMaskConfig, self.cfg)
        self.mask_dimension_option = resolved_config.mask_dimension_option
        self.model = self.__init_mask_model()

    def __init_mask_model(self):
        target_axis_count = self._target_axis_count(self.mask_dimension_option)
        return self._init_model(target_axis_count)

    def forward(
        self,
        weight_params: Tensor,
        logits: Tensor,
    ) -> Tensor:
        axis_scores = self._compute_generator_soft_values(logits)
        hard_mask = self._compute_hard_mask(axis_scores)
        soft_mask = self._compute_soft_mask(axis_scores)
        axis_broadcast_dim = self._target_axis_broadcast_dim(self.mask_dimension_option)
        return self._apply_hybrid_mask(
            weight_params,
            hard_mask,
            soft_mask,
            axis_broadcast_dim=axis_broadcast_dim,
        )
