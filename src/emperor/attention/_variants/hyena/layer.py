import math
from typing import TYPE_CHECKING, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from emperor.attention._token_mixer import LearnedTokenMixer
from emperor.attention._variants.hyena.processing import HyenaRecurrence
from emperor.attention._variants.hyena.validation import HyenaMixerValidator

if TYPE_CHECKING:
    from emperor.attention._config import HyenaMixerConfig
    from emperor.attention._runtime import AttentionProjectionState


class HyenaMixer(LearnedTokenMixer):
    """Causal short filtering followed by order minus one gated long convolutions.

    The implicit filter is independent of the token values and padding. Its
    auxiliary loss covers all T physical lags once per call, even for an empty
    support. The token projections account only for unmasked token rows.
    """

    VALIDATOR = HyenaMixerValidator
    filter_model: nn.Module
    decay_rates: Tensor

    def _build_mixer(self) -> None:
        super()._build_mixer()
        cfg = cast("HyenaMixerConfig", self.cfg)
        width = self.embedding_dim if cfg.hidden_dim is None else cfg.hidden_dim
        order = 2 if cfg.order is None else cfg.order
        filter_dim = 16 if cfg.filter_dim is None else cfg.filter_dim
        kernel = 3 if cfg.kernel_size is None else cfg.kernel_size
        channels = (order + 1) * width
        self.short_filter = nn.Conv1d(channels, channels, kernel, groups=channels)
        self.lag_embedding = nn.Linear(3, filter_dim)
        self.frequency = nn.Parameter(torch.ones(filter_dim))
        self.diagonal = nn.Parameter(torch.randn(order - 1, width))
        rates = torch.linspace(
            math.log(100) / 1.5, math.log(100) / 0.3, self.diagonal.numel()
        )
        self.register_buffer("decay_rates", rates.reshape_as(self.diagonal))

    def _mix(
        self, tokens: Tensor, excluded: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        state = self._projection_state(excluded)
        inputs = self._project(tokens, self.input_model, state).transpose(1, 2)
        if excluded is not None:
            inputs = inputs.masked_fill(excluded[:, None], 0)
        left = self.short_filter.kernel_size[0] - 1
        short = self.short_filter(F.pad(inputs, (left, 0)))
        if excluded is not None:
            # Remove the short convolution's bias and context at padding slots.
            short = short.masked_fill(excluded[:, None], 0)
        kernels = self.__lag_kernels(tokens.size(1), state)
        mixed = HyenaRecurrence.apply(short, kernels, self.diagonal)
        output = self._project(mixed, self.output_model, state)
        return output, state.auxiliary_loss

    def __lag_kernels(self, length: int, state: "AttentionProjectionState") -> Tensor:
        # Lags depend on configured capacity so a shorter call keeps the same prefix.
        dtype = (
            torch.float64 if self.frequency.dtype == torch.float64 else torch.float32
        )
        index = torch.arange(length, device=self.frequency.device, dtype=dtype)
        position = index / max(self.sequence_length - 1, 1)
        phase = index * (2 * math.pi / self.sequence_length)
        coordinates = torch.stack((position, phase.cos(), phase.sin()), dim=-1)
        hidden = self.lag_embedding(coordinates.to(self.frequency.dtype))
        features = (hidden * self.frequency).sin()
        # Lag rows are independent of batch size and the per-sample token mask.
        filter_state = self._projection_state(None)
        raw = self._project(features, self.filter_model, filter_state)
        state.add_loss(filter_state.auxiliary_loss)
        envelope = (-self.decay_rates.abs()[..., None] * position).exp()
        return raw.T.reshape(*self.diagonal.shape, length) * envelope
