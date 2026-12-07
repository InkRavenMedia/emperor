import torch
from torch import Tensor

from emperor.augmentations.adaptive_parameters._weights.base import (
    DynamicWeightAbstract,
)
from emperor.augmentations.adaptive_parameters._weights.config import (
    LayeredWeightedBankDynamicWeightConfig,
)
from emperor.augmentations.adaptive_parameters._weights.depth_mapping import (
    DepthMappingHandlerConfig,
    DepthMappingLayerStack,
)


class LayeredWeightedBankDynamicWeight(DynamicWeightAbstract):
    def __init__(
        self,
        cfg: LayeredWeightedBankDynamicWeightConfig,
        overrides: LayeredWeightedBankDynamicWeightConfig | None = None,
    ):
        super().__init__(cfg, overrides)
        self.bank_expansion_factor: int = self.cfg.bank_expansion_factor.value
        weight_bank_shape = self.__get_weight_bank_shape()
        self.weight_bank = self._init_parameter_bank(weight_bank_shape)
        self.model = self._init_model()

    def __get_weight_bank_shape(self) -> tuple[int, int, int, int]:
        broadcast_batch = 1
        return (
            broadcast_batch,
            self.generator_depth,
            self.bank_expansion_factor * self.input_dim,
            self.output_dim,
        )

    def _init_model(self) -> DepthMappingLayerStack:
        overrides = DepthMappingHandlerConfig(
            input_dim=self.input_dim,
            output_dim=self.input_dim * self.bank_expansion_factor,
        )
        return super()._init_model(overrides)

    def forward(
        self,
        weight_params: Tensor,
        X: Tensor,
    ) -> Tensor:
        bank_logits = self.model(X)
        weighted_bank = self.__apply_bank_distribution(bank_logits)
        weight_update = self.__reduce_weighted_bank(weighted_bank)
        decayed_weight_params = self._maybe_apply_weight_decay(weight_params)
        return decayed_weight_params + weight_update

    def __apply_bank_distribution(self, bank_logits: Tensor) -> Tensor:
        bank_distribution = torch.softmax(bank_logits, dim=-1)
        broadcast_bank_distribution = bank_distribution.unsqueeze(dim=-1)
        return self.weight_bank * broadcast_bank_distribution

    def __reduce_weighted_bank(self, weighted_bank: Tensor) -> Tensor:
        split_weights_by_factor_shape = self.__get_split_weights_by_factor_shape()
        split_weights_by_factor = weighted_bank.view(split_weights_by_factor_shape)
        return split_weights_by_factor.sum(dim=(1, 3))

    def __get_split_weights_by_factor_shape(self) -> tuple[int, int, int, int, int]:
        return (
            -1,
            self.generator_depth,
            self.input_dim,
            self.bank_expansion_factor,
            self.output_dim,
        )
