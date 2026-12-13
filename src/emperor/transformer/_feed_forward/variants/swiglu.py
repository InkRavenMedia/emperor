from typing import cast

import torch.nn.functional as F
from torch import Tensor

from emperor.nn import Module
from emperor.transformer._feed_forward.config import SwiGLUFeedForwardConfig
from emperor.transformer._feed_forward.validation import SwiGLUFeedForwardValidator
from emperor.transformer._validation import TransformerValidator


class SwiGLUFeedForward(Module):
    """Three native dense, bias-free projections implementing SwiGLU."""

    VALIDATOR = SwiGLUFeedForwardValidator
    CONFIG_VALIDATOR = TransformerValidator

    def __init__(
        self,
        cfg: SwiGLUFeedForwardConfig,
        overrides: SwiGLUFeedForwardConfig | None = None,
    ) -> None:
        from emperor.linears import LinearLayerConfig

        super().__init__()
        self.CONFIG_VALIDATOR.validate_config_family(
            cfg, overrides, SwiGLUFeedForwardConfig
        )
        self.cfg = self._override_config(cfg, overrides)
        self.VALIDATOR.validate_config(self.cfg)
        self.input_dim = cast(int, self.cfg.input_dim)
        self.output_dim = cast(int, self.cfg.output_dim)
        self.gate = LinearLayerConfig(
            input_dim=self.cfg.input_dim,
            output_dim=self.cfg.hidden_dim,
            bias_flag=False,
        ).build()
        self.up = LinearLayerConfig(
            input_dim=self.cfg.input_dim,
            output_dim=self.cfg.hidden_dim,
            bias_flag=False,
        ).build()
        self.down = LinearLayerConfig(
            input_dim=self.cfg.hidden_dim,
            output_dim=self.cfg.output_dim,
            bias_flag=False,
        ).build()

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        self.VALIDATOR.validate_input(features, self.input_dim)
        leading_shape = features.shape[:-1]
        flat_features = features.reshape(-1, self.input_dim)
        hidden = F.silu(self.gate(flat_features)) * self.up(flat_features)
        output = self.down(hidden).reshape(*leading_shape, self.output_dim)
        return output, output.new_zeros(())
