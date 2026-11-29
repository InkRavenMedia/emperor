from torch import Tensor

from emperor.augmentations.adaptive_parameters._biases.base import DynamicBiasAbstract
from emperor.augmentations.adaptive_parameters._biases.config import (
    AdditiveDynamicBiasConfig,
)
from emperor.layers import ActivationOptions, Layer


class AdditiveDynamicBias(DynamicBiasAbstract):
    def __init__(
        self,
        cfg: AdditiveDynamicBiasConfig,
        overrides: AdditiveDynamicBiasConfig | None = None,
    ):
        super().__init__(cfg, overrides)
        self.gate_activation = self.cfg.gate_activation
        self.model = self._init_model(self.output_dim)

    def forward(self, bias_params: Tensor, logits: Tensor) -> Tensor:
        self.VALIDATOR.ensure_parameters_exist(bias_params)
        bias_params = self._maybe_apply_bias_decay(bias_params)
        generated_bias_offset = Layer.forward_hidden(self.model, logits)
        if self.gate_activation is not ActivationOptions.DISABLED:
            generated_bias_offset = self.gate_activation(generated_bias_offset)
        return bias_params + generated_bias_offset
