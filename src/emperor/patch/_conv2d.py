import torch.nn as nn
from torch import Tensor

from emperor.nn import Module
from emperor.patch._config import Conv2dLayerConfig
from emperor.patch._validation import Conv2dLayerValidator


class Conv2dLayer(Module):
    VALIDATOR = Conv2dLayerValidator

    def __init__(
        self,
        cfg: Conv2dLayerConfig,
        overrides: Conv2dLayerConfig | None = None,
    ) -> None:
        super().__init__()
        self.cfg = self._override_config(cfg, overrides)
        self.VALIDATOR.validate(self)

        assert self.cfg.input_dim is not None
        assert self.cfg.output_dim is not None
        assert self.cfg.kernel_size is not None
        assert self.cfg.stride is not None
        assert self.cfg.padding is not None
        assert self.cfg.bias_flag is not None
        self.input_dim = self.cfg.input_dim
        self.output_dim = self.cfg.output_dim
        self.kernel_size = self.cfg.kernel_size
        self.stride = self.cfg.stride
        self.padding = self.cfg.padding
        self.bias_flag = self.cfg.bias_flag
        self.model = nn.Conv2d(
            in_channels=self.input_dim,
            out_channels=self.output_dim,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            bias=self.bias_flag,
        )

    def forward(self, X: Tensor) -> Tensor:
        self.VALIDATOR.validate_forward_inputs(X, self.input_dim)
        return self.model(X)
