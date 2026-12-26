import torch
from torch import Tensor

from emperor._validation import DistributedForward
from emperor.neuron._axons.validation import AxonsValidator
from emperor.neuron._config import AxonsConfig
from emperor.nn import Module


class Axons(Module):
    VALIDATOR = AxonsValidator

    def __init__(
        self,
        cfg: AxonsConfig,
        overrides: AxonsConfig | None = None,
    ) -> None:
        super().__init__()
        self.VALIDATOR.validate_config_types(cfg, overrides, AxonsConfig)
        self.cfg: AxonsConfig = self._override_config(cfg, overrides)
        self.memory_config = self.cfg.memory_config
        self.VALIDATOR.validate(self)
        self.memory_model = self.__maybe_build_memory_model()

    def __maybe_build_memory_model(self) -> Module | None:
        if self.memory_config is None:
            return None
        return self._build_from_config(
            self.memory_config,
            input_dim=self.memory_config.input_dim,
            output_dim=self.memory_config.input_dim,
        )

    def forward(self, input: Tensor) -> Tensor:
        self.VALIDATOR.validate_forward_input(input)
        if self.memory_model is None:
            return input
        return self.memory_model(input)

    def process_sequence(self, hidden: Tensor, padding_mask: Tensor | None) -> Tensor:
        if self.memory_model is None:
            return hidden
        # A peer may skip this call even when our own mask is absent.
        DistributedForward.check_conditional(self.memory_model)
        if padding_mask is None:
            return self(hidden.flatten(0, 1)).reshape_as(hidden)
        excluded = (
            padding_mask
            if padding_mask.dtype == torch.bool
            else padding_mask.isneginf()
        )
        valid = ~excluded
        if not valid.any():
            return hidden
        output = hidden.clone()
        output[valid] = self(hidden[valid])
        return output
