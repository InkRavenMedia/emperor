from torch import Tensor

from emperor.augmentations.adaptive_parameters._biases.base import DynamicBiasAbstract
from emperor.augmentations.adaptive_parameters._biases.config import (
    MultiplicativeDynamicBiasConfig,
)
from emperor.layers import ActivationOptions, Layer


class MultiplicativeDynamicBias(DynamicBiasAbstract):
    def __init__(
        self,
        cfg: MultiplicativeDynamicBiasConfig,
        overrides: MultiplicativeDynamicBiasConfig | None = None,
    ):
        super().__init__(cfg, overrides)
        self.gate_activation = self.cfg.gate_activation
        self.model = self._init_model(self.output_dim)

    def forward(self, bias_params: Tensor, logits: Tensor) -> Tensor:
        self.VALIDATOR.ensure_parameters_exist(bias_params)
        bias_scale = Layer.forward_hidden(self.model, logits)
        if self.gate_activation != ActivationOptions.DISABLED:
            bias_scale = self.gate_activation(bias_scale)
        return bias_params * bias_scale
