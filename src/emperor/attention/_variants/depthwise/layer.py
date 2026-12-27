from typing import Literal, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor.attention._config import DepthwiseMixerConfig
from emperor.attention._token_mixer import TokenMixer
from emperor.attention._variants.depthwise.validation import DepthwiseMixerValidator


class DepthwiseMixer(TokenMixer):
    """Independent spatial filters on token rows or a row-major patch grid."""

    cfg: DepthwiseMixerConfig
    VALIDATOR = DepthwiseMixerValidator

    def _build_mixer(self) -> None:
        cfg = self.cfg
        kernel_size = 3 if cfg.kernel_size is None else cfg.kernel_size
        dilation = 1 if cfg.dilation is None else cfg.dilation
        self.grid_shape = cfg.grid_shape
        self.special_tokens = 0 if cfg.special_tokens is None else cfg.special_tokens
        self.pool_prefix = cfg.special_token_pool_flag is True
        self.padding_mode = cast(
            Literal["zeros", "reflect", "replicate", "circular"],
            "zeros" if cfg.padding_mode is None else cfg.padding_mode,
        )
        span = dilation * (kernel_size - 1)
        self.left_padding = span if self.causal_attention_mask_flag else 0
        self.centered_padding = 0 if self.causal_attention_mask_flag else span // 2
        self.VALIDATOR.validate_length(self, self.sequence_length)
        convolution = nn.Conv1d if self.grid_shape is None else nn.Conv2d
        self.convolution = convolution(
            in_channels=self.embedding_dim,
            out_channels=self.embedding_dim,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=self.centered_padding,
            padding_mode=self.padding_mode,
            groups=self.embedding_dim,
            bias=cfg.bias_flag is not False,
        )

    def _mix(self, tokens: Tensor, excluded: Tensor | None) -> tuple[Tensor, None]:
        channels = tokens[:, self.special_tokens :].transpose(1, 2)
        if self.grid_shape is not None:
            channels = torch.unflatten(channels, -1, self.grid_shape)
        elif self.left_padding:
            channels = F.pad(channels, (self.left_padding, 0))

        mixed = self.convolution(channels).flatten(2).transpose(1, 2)
        if not self.special_tokens:
            return mixed, None
        prefix = tokens[:, : self.special_tokens]
        if self.pool_prefix:
            prefix = self.__pool_tokens(mixed, excluded).expand_as(prefix)
        return torch.cat((prefix, mixed), dim=1), None

    def __pool_tokens(self, mixed: Tensor, excluded: Tensor | None) -> Tensor:
        if excluded is None:
            return mixed.mean(dim=1, keepdim=True)
        invalid = excluded[:, self.special_tokens :, None]
        count = (~invalid).sum(dim=1, keepdim=True).clamp_min(1)
        dtype = torch.float64 if mixed.dtype == torch.float64 else torch.float32
        total = mixed.masked_fill(invalid, 0).sum(dim=1, keepdim=True, dtype=dtype)
        return (total / count).to(mixed.dtype)
