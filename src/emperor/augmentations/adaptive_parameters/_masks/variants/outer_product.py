from typing import cast

import torch
from torch import Tensor

from emperor.augmentations.adaptive_parameters._masks.base import AxisMaskAbstract
from emperor.augmentations.adaptive_parameters._masks.config import (
    OuterProductMaskConfig,
)
from emperor.layers import Layer


class OuterProductMask(AxisMaskAbstract):
    def __init__(
        self,
        cfg: OuterProductMaskConfig,
        overrides: OuterProductMaskConfig | None = None,
    ):
        super().__init__(cfg, overrides)
        resolved_config = cast(OuterProductMaskConfig, self.cfg)
        self.share_generator_flag = resolved_config.share_generator_flag is True
        input_model = self._init_model(self.input_dim)
        if self.share_generator_flag:
            self.model = input_model
        else:
            self.input_model = input_model
            self.output_model = self._init_model(self.output_dim)

    def forward(self, weight_params: Tensor, logits: Tensor) -> Tensor:
        input_vectors, output_vectors = self.__generate_vectors(logits)
        outer_product = torch.einsum("bi,bj->bij", input_vectors, output_vectors)
        scores = torch.sigmoid(outer_product)
        hard_mask = self._compute_hard_mask(scores)
        soft_mask = self._compute_soft_mask(scores)
        return self._apply_hybrid_mask(weight_params, hard_mask, soft_mask)

    def __generate_vectors(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        if self.share_generator_flag:
            vectors = Layer.forward_hidden(self.model, logits)
            return vectors, vectors
        input_vectors = Layer.forward_hidden(self.input_model, logits)
        output_vectors = Layer.forward_hidden(self.output_model, logits)
        return input_vectors, output_vectors
