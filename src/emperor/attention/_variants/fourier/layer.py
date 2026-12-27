from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

from emperor.attention._config import FourierMixerConfig
from emperor.attention._token_mixer import TokenMixer
from emperor.attention._variants.fourier.validation import FourierMixerValidator

if TYPE_CHECKING:

    class _FourierOps(Protocol):
        def fft2(
            self, inputs: Tensor, *, dim: tuple[int, int], norm: str | None
        ) -> Tensor: ...


class FourierMixer(TokenMixer):
    """FNet's two-axis transform on a fixed, zero-padded token lattice."""

    cfg: FourierMixerConfig
    VALIDATOR = FourierMixerValidator

    def _mix(self, tokens: Tensor, excluded: Tensor | None) -> tuple[Tensor, None]:
        # CPU and non-power-of-two accelerator FFTs need at least float32.
        samples = (
            tokens.float()
            if tokens.dtype in (torch.float16, torch.bfloat16)
            else tokens
        )
        fourier = cast("_FourierOps", torch.fft)
        spectrum = fourier.fft2(samples, dim=(-2, -1), norm=self.cfg.fft_norm)
        # Release the imaginary values instead of returning a strided complex-storage view.
        return spectrum.real.to(dtype=tokens.dtype, copy=True), None
