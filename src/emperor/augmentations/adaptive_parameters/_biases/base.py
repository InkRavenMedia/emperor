from torch import Tensor

from emperor.augmentations.adaptive_parameters._biases.config import (
    DynamicBiasConfig,
)
from emperor.augmentations.adaptive_parameters._biases.validation import (
    DynamicBiasValidator,
)
from emperor.augmentations.adaptive_parameters._decay.base import DecayAbstract
from emperor.layers import Layer, LayerStack, LayerStackConfig
from emperor.nn import Module


class DynamicBiasAbstract(Module):
    """Common runtime contract and setup for dynamic-bias variants."""

    VALIDATOR = DynamicBiasValidator

    def __init__(
        self,
        cfg: "DynamicBiasConfig",
        overrides: "DynamicBiasConfig | None" = None,
    ):
        super().__init__()
        self.cfg: DynamicBiasConfig = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)
        self.input_dim = self.cfg.input_dim
        self.output_dim = self.cfg.output_dim
        self._decay_policy = self.__init_decay_policy()
        self.model_config = self.cfg.model_config

    def get_auxiliary_loss(self) -> Tensor | None:
        return None

    def __init_decay_policy(self) -> DecayAbstract | None:
        decay_config = self.cfg.decay_config
        if decay_config is None:
            return None
        return decay_config.build()

    def _init_model(self, output_dim: int) -> "Layer | LayerStack":
        overrides = LayerStackConfig(
            input_dim=self.input_dim,
            output_dim=output_dim,
        )
        generator_model = self.model_config.build(overrides)
        self.VALIDATOR.validate_generator_model(generator_model)
        return generator_model

    def _maybe_apply_bias_decay(self, bias_params: Tensor) -> Tensor:
        if self._decay_policy is None:
            return bias_params
        return self._decay_policy(bias_params)
