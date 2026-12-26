from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from emperor.neuron._feedback import FeedbackOutput, NeuronFeedbackConfig
    from emperor.neuron._neuron.core import Neuron


@dataclass
class ActiveVisit:
    neuron: Neuron
    updating: bool
    restored: Tensor | None = None
    private_loss: Tensor | None = None

    def capture(
        self, neuron: Neuron, output: Tensor, loss: Tensor | None
    ) -> Tensor | None:
        if neuron is not self.neuron:
            return loss
        if self.restored is not None:
            raise RuntimeError("The same visit produced two Nucleus responses.")
        self.restored = output
        if self.updating and loss is not None:
            self.private_loss = loss
            return loss.detach()
        return loss


@dataclass(frozen=True)
class VisitFeedback:
    config: NeuronFeedbackConfig
    edge: Tensor
    input: Tensor
    restored: Tensor
    local: Tensor
    valid: Tensor
    predictions: FeedbackOutput
    memory_valid: Tensor | None = None

    @staticmethod
    def square_scale(peak: Tensor, elements: int) -> Tensor | None:
        # A difference can be twice the peak, or a squared residual weighted
        # by up to four. Leave a factor of two for rounding in the reduction.
        limit = math.sqrt(torch.finfo(peak.dtype).max / (8 * max(1, elements)))
        # Skip the scaling kernels for ordinary CPU values. On accelerators,
        # keep the entire decision on-device to avoid a synchronization.
        if peak.device.type == "cpu" and float(peak.amax()) <= limit:
            return None
        _, exponent = torch.frexp(peak / limit)
        return torch.ldexp(torch.ones_like(peak), exponent.clamp_min_(0))

    @torch.no_grad()
    def relative_error(self) -> Tensor:
        prediction = self.predictions.reconstruction
        if prediction is None:
            raise RuntimeError("Readiness requires a reconstruction prediction.")
        if not self.input.numel():
            return self.input.new_zeros(self.input.size(0))

        dtype = torch.promote_types(self.input.dtype, prediction.dtype)
        dtype = torch.promote_types(dtype, torch.float32)
        invalid = ~self.valid[..., None]
        target = self.input.to(dtype).masked_fill(invalid, 0)
        prediction = prediction.to(dtype).masked_fill(invalid, 0)
        peak = torch.maximum(target.abs().amax((1, 2)), prediction.abs().amax((1, 2)))
        elements = target.size(1) * target.size(2)
        # Scale epsilon above the number of terms in the sum. Otherwise every
        # square can round to zero even when their normalized sum is nonzero.
        # 2**14 covers 1/sqrt(1e-8), then round sqrt(elements) up to a power of two.
        factor = 1 << (14 + ((elements - 1).bit_length() + 1) // 2)
        scale = VisitFeedback.square_scale(peak, elements * factor**2)
        epsilon: float | Tensor = 1e-8 * factor**2
        if scale is None:
            target.mul_(factor)
            prediction.mul_(factor)
        else:
            scale.div_(factor)
            target.div_(scale[:, None, None])
            prediction.div_(scale[:, None, None])
            epsilon = (1e-8 / scale) / scale
        error = prediction.sub_(target).square_().sum((1, 2))
        return error / (target.square_().sum((1, 2)) + epsilon)
