from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor

if TYPE_CHECKING:

    class _FourierOps(Protocol):
        def rfft(self, inputs: Tensor, *, n: int) -> Tensor: ...
        def irfft(self, inputs: Tensor, *, n: int) -> Tensor: ...


class HyenaRecurrence:
    """Apply the short-filter gates in reverse order, ending with gate zero."""

    @staticmethod
    def apply(projected: Tensor, kernels: Tensor, diagonal: Tensor) -> Tensor:
        # Keep the FFT and interleaved products in at least single precision.
        dtype = torch.float64 if projected.dtype == torch.float64 else torch.float32
        *gates, values = projected.to(dtype).chunk(diagonal.size(0) + 2, dim=1)
        length = values.size(-1)
        fourier = cast("_FourierOps", torch.fft)
        # Pad to at least 2T-1 to implement a linear, causal convolution.
        size = 2 * length
        spectra = fourier.rfft(kernels.to(dtype), n=size)
        for stage, gate in enumerate(reversed(gates[1:])):
            gated = values * gate
            products = fourier.rfft(gated, n=size) * spectra[stage]
            convolved = fourier.irfft(products, n=size)[..., :length]
            values = convolved + gated * diagonal[stage, :, None]
        return (values * gates[0]).transpose(1, 2).to(projected.dtype)
