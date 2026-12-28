from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from emperor.layers._composition.recurrent.runtime.projection import RecurrentProjection
from emperor.nn import Module

if TYPE_CHECKING:
    from emperor.config import ConfigBase


@dataclass(frozen=True)
class FeaturePosterior:
    """One diagonal Gaussian per feature vector, or a deterministic code."""

    mean: Tensor
    log_variance: Tensor | None

    def rsample(self) -> Tensor:
        if self.log_variance is None:
            return self.mean
        scale = (self.log_variance * 0.5).exp()
        return self.mean + scale * torch.randn_like(self.mean)

    def divergence(self) -> Tensor:
        if self.log_variance is None:
            return torch.zeros_like(self.mean)
        return 0.5 * (
            self.mean.square() + self.log_variance.exp() - self.log_variance - 1
        )


class ThoughtBlockCodec(Module):
    """Reusable feature encoder and decoder with an optional variational posterior."""

    def __init__(
        self,
        width: int,
        channels: int,
        encoder_config: ConfigBase | None,
        decoder_config: ConfigBase | None,
        *,
        variational: bool,
    ) -> None:
        super().__init__()
        self.encoder = RecurrentProjection(encoder_config, width, channels)
        self.decoder = RecurrentProjection(decoder_config, channels, width)
        self.log_variance = (
            RecurrentProjection(encoder_config, width, channels)
            if variational
            else None
        )

    def encode(self, features: Tensor) -> Tensor:
        return self.encoder(features)

    def decode(self, codes: Tensor) -> Tensor:
        return self.decoder(codes)

    def posterior(self, features: Tensor) -> FeaturePosterior:
        mean = self.encode(features)
        log_variance = None
        if self.log_variance is not None:
            # Keep variance and the KL term finite under reduced precision.
            precision = torch.promote_types(features.dtype, torch.float32)
            log_variance = self.log_variance(features).to(precision).clamp(-20, 10)
            mean = mean.to(precision)
        return FeaturePosterior(mean, log_variance)
