from dataclasses import replace

import torch
from torch import Tensor

from emperor.augmentations.adaptive_parameters._weights.base import (
    DynamicWeightAbstract,
)
from emperor.augmentations.adaptive_parameters._weights.config import (
    MatrixWeightsMixtureConfig,
)
from emperor.augmentations.adaptive_parameters._weights.validation import (
    MatrixWeightsMixtureValidator,
)
from emperor.layers import LayerStack, LayerStackConfig
from emperor.nn import SoftSlotRouting


class MatrixWeightsMixture(DynamicWeightAbstract):
    VALIDATOR = MatrixWeightsMixtureValidator

    def __init__(
        self,
        cfg: MatrixWeightsMixtureConfig,
        overrides: MatrixWeightsMixtureConfig | None = None,
    ):
        super().__init__(cfg, overrides)
        self.num_experts: int = self.cfg.num_experts
        self.parameter_bank_shape = self.__get_parameter_bank_shape()
        self.parameter_bank = self._init_parameter_bank(self.parameter_bank_shape)
        self.model = self.__init_router_model()
        self.routing = SoftSlotRouting()

    def __get_parameter_bank_shape(self) -> tuple[int, int, int]:
        return (
            self.num_experts,
            self.input_dim,
            self.output_dim,
        )

    def __init_router_model(self) -> LayerStack:
        model_overrides = LayerStackConfig(
            input_dim=self.input_dim, output_dim=self.num_experts
        )
        return self.cfg.model_config.build(model_overrides)

    @classmethod
    def validate_owner_config(cls, cfg, *, input_dim, output_dim) -> None:
        cls.VALIDATOR.validate_matrix_mixture_owner_dimensions(
            cfg, input_dim=input_dim, output_dim=output_dim
        )
        owner_config = replace(cfg, input_dim=input_dim, output_dim=output_dim)
        cls.VALIDATOR.validate_initialization_config(owner_config)

    def forward(
        self,
        weight_params: Tensor,
        context: Tensor,
    ) -> Tensor:
        self.VALIDATOR.validate_forward_inputs(self, weight_params, context)
        bank_logits, dispatch_weights = self.__route_parameter_bank(context)
        pooled_bank_vectors = self.__pool_parameter_bank(dispatch_weights)
        return self.__apply_weight_update(
            weight_params, pooled_bank_vectors, bank_logits
        )

    def __route_parameter_bank(self, context: Tensor) -> tuple[Tensor, Tensor]:
        bank_logits = self.model.forward_hidden(context)
        dispatch_weights = self.routing.compute_dispatch_weights(
            bank_logits.unsqueeze(-1)
        )
        return bank_logits, dispatch_weights

    def __pool_parameter_bank(self, dispatch_weights: Tensor) -> Tensor:
        pooling_dtype = torch.promote_types(
            self.parameter_bank.dtype, dispatch_weights.dtype
        )
        bank_vectors = self.parameter_bank.flatten(1).to(pooling_dtype)
        return self.routing.pool_tokens_with_dispatch_weights(
            bank_vectors, dispatch_weights.to(pooling_dtype)
        )

    def __apply_weight_update(
        self,
        weight_params: Tensor,
        pooled_bank_vectors: Tensor,
        bank_logits: Tensor,
    ) -> Tensor:
        weight_update = pooled_bank_vectors.reshape(-1, self.input_dim, self.output_dim)
        update_dtype = torch.promote_types(self.parameter_bank.dtype, bank_logits.dtype)
        decayed_weight_params = self._maybe_apply_weight_decay(weight_params)
        return decayed_weight_params + weight_update.to(update_dtype)
