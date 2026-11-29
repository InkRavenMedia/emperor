from copy import deepcopy
from dataclasses import replace

import torch
from torch import Tensor

from emperor.augmentations.adaptive_parameters._biases.base import DynamicBiasAbstract
from emperor.augmentations.adaptive_parameters._biases.config import (
    MatrixBiasMixtureConfig,
)
from emperor.augmentations.adaptive_parameters._biases.validation import (
    MatrixBiasMixtureValidator,
)
from emperor.nn import SoftSlotRouting


class MatrixBiasMixture(DynamicBiasAbstract):
    VALIDATOR = MatrixBiasMixtureValidator

    def __init__(
        self,
        cfg: MatrixBiasMixtureConfig,
        overrides: MatrixBiasMixtureConfig | None = None,
    ):
        if overrides is not None:
            self.VALIDATOR.validate_config_fields(overrides)
        config = deepcopy(self._override_config(cfg, overrides))
        super().__init__(config)
        self.num_experts = self.cfg.num_experts
        self.parameter_bank_shape = (self.num_experts, self.output_dim)
        self.parameter_bank = self._init_parameter_bank(self.parameter_bank_shape)
        self.model = self._init_model(self.num_experts)
        self.routing = SoftSlotRouting()

    @classmethod
    def validate_owner_config(cls, cfg, *, input_dim, output_dim) -> None:
        """Preflight the effective configuration without constructing parameters."""
        cls.VALIDATOR.validate_config_fields(cfg)
        for name, value in (("input_dim", input_dim), ("output_dim", output_dim)):
            cls.VALIDATOR.validate_matching_value(name, getattr(cfg, name), value)
        owner_config = replace(cfg, input_dim=input_dim, output_dim=output_dim)
        cls.VALIDATOR.validate_initialization_config(owner_config)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        if any(key.startswith(f"{prefix}sampler.") for key in state_dict):
            raise RuntimeError(
                f"Legacy MatrixBiasMixture sampler checkpoint at {prefix or '<root>'} "
                "is incompatible with dense scorer state."
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(
        self,
        bias_params: Tensor,
        context: Tensor,
    ) -> Tensor:
        self.VALIDATOR.validate_forward_inputs(self, bias_params, context)
        bank_logits = self.model.forward_hidden(context)
        dispatch_weights = self.routing.compute_dispatch_weights(
            bank_logits.unsqueeze(-1)
        )
        pooling_dtype = torch.promote_types(
            self.parameter_bank.dtype, dispatch_weights.dtype
        )
        pooled_bias = self.routing.pool_tokens_with_dispatch_weights(
            self.parameter_bank.to(pooling_dtype), dispatch_weights.to(pooling_dtype)
        ).squeeze(1)
        update_dtype = torch.promote_types(self.parameter_bank.dtype, bank_logits.dtype)
        return self._maybe_apply_bias_decay(bias_params) + pooled_bias.to(update_dtype)
