import math
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor


class Entmax(torch.autograd.Function):
    """Fixed-alpha simplex projection with an implicit derivative on its support."""

    if TYPE_CHECKING:

        @classmethod
        def apply(cls, *args: Any, **kwargs: Any) -> Tensor: ...

    @staticmethod
    def forward(ctx: Any, logits: Tensor, alpha: float) -> Tensor:
        scores = logits if logits.dtype == torch.float64 else logits.float()
        maximum = scores.amax(dim=-1, keepdim=True)
        empty = maximum.isneginf()
        maximum = maximum.masked_fill(empty, 0)
        if alpha == 2.0:
            probabilities = Entmax.__sparsemax(scores, maximum, empty)
        elif alpha == 1.5:
            probabilities = Entmax.__entmax15(scores - maximum)
        else:
            probabilities = Entmax.__bisect(scores - maximum, alpha)
        probabilities.masked_fill_(scores.isneginf(), 0)
        # Reproject round-off in long tied rows while keeping empty support exactly zero.
        mass = probabilities.sum(dim=-1, keepdim=True)
        probabilities.div_(mass.masked_fill(empty, 1))
        ctx.save_for_backward(probabilities)
        ctx.alpha = alpha
        return probabilities.to(logits.dtype)

    @staticmethod
    def __entmax15(centered: Tensor) -> Tensor:
        # The threshold lies in [-1, 0]. Clipping here avoids squaring infinities.
        scores = (centered * 0.5).clamp_min(-1)
        ordered = scores.sort(dim=-1, descending=True).values
        # At each ordered score, accumulate the distances from the higher
        # scores and their squared sum. Equal scores leave both unchanged.
        previous_count = torch.arange(
            scores.size(-1), device=scores.device, dtype=scores.dtype
        )
        gaps = -torch.diff(ordered, dim=-1, prepend=ordered[..., :1])
        increments = previous_count * gaps
        distances = increments.cumsum(-1)
        squared = (gaps * (2 * distances - increments)).cumsum(-1)

        # The last active score has squared distance below unit mass.
        # Solve count * offset² + 2 * distance * offset = remaining.
        # Rationalizing the positive root preserves small positive offsets.
        index = (squared < 1).sum(dim=-1, keepdim=True) - 1
        distance = distances.gather(-1, index)
        remaining = 1 - squared.gather(-1, index)
        offset = remaining / (
            distance + (distance.square() + (index + 1) * remaining).sqrt()
        )
        return (scores - ordered.gather(-1, index) + offset).clamp_min_(0).square_()

    @staticmethod
    def __sparsemax(scores: Tensor, maximum: Tensor, empty: Tensor) -> Tensor:
        # The threshold maximizes (prefix sum - 1) / prefix size. Computing
        # only in max-shifted coordinates can round a positive gap to zero
        # and drop the corresponding term from the support Jacobian.
        ordered, permutation = scores.sort(dim=-1, descending=True)
        rank = torch.arange(
            1, scores.size(-1) + 1, device=scores.device, dtype=scores.dtype
        )
        pivot = Entmax.__sparse_pivot(ordered, maximum, empty, rank)
        # TwoDiff retains the rounding error of the original subtraction.
        # The cutoff is at most one below the maximum. Clipping differences
        # well outside support also handles -inf and overflow in opposite signs.
        difference = (ordered - pivot).clamp_min_(-2)
        recovered = ordered - difference
        low = (ordered - (difference + recovered)) + (recovered - pivot)
        low.masked_fill_(difference <= -2, 0)
        del ordered, recovered

        # Keep the low terms separate until the unit mass has been
        # subtracted. Even a tiny positive margin changes the derivative.
        if scores.dtype == torch.float32 and scores.device.type != "mps":
            # A double accumulator can hold two single-precision mantissas.
            # Separate the near-zero tail before summing the leading scores.
            high, remainder = Entmax.__split(difference, 51)
            prefix = high.cumsum(-1, dtype=torch.float64).sub_(1)
            prefix.add_(remainder.double().add_(low).cumsum_(-1))
        else:
            # Without a wider accumulator, split both sums. Reserve two
            # bits for the integer part of each nearby prefix.
            bits = 53 if scores.dtype == torch.float64 else 24
            high, remainder = Entmax.__split(difference, bits - 2)
            prefix = high.cumsum_(-1).sub_(1).add_(remainder.cumsum_(-1))
            high, remainder = Entmax.__split(low, 2 * bits - 2)
            prefix.add_(high.cumsum_(-1)).add_(remainder.cumsum_(-1))
        threshold = prefix.div_(rank).amax(dim=-1, keepdim=True).to(scores.dtype)
        positive = difference.sub_(threshold).add_(low).clamp_min_(0)
        return torch.empty_like(positive).scatter_(-1, permutation, positive)

    @staticmethod
    def __sparse_pivot(
        ordered: Tensor, maximum: Tensor, empty: Tensor, rank: Tensor
    ) -> Tensor:
        # Shift around an actual score near the provisional boundary.
        # In a nonempty row the maximum is within one of the threshold.
        # A near-zero cutoff needs the original small scores. Center
        # only large rows where the prefix sums might otherwise overflow.
        # The cutoff is at least -2 and a finite maximum is within one
        # of it. Keep clipped values farther away so a masked key can
        # never be chosen as the pivot of a nonempty row.
        origin = maximum.masked_fill(maximum.abs() <= 1, 0)
        shifted = (ordered - origin).clamp_min_(-4)
        estimate = shifted.cumsum(-1).sub_(1).div_(rank).amax(dim=-1, keepdim=True)
        nearest = shifted.sub_(estimate).abs_().argmin(dim=-1, keepdim=True)
        return ordered.gather(-1, nearest).masked_fill_(empty, 0)

    @staticmethod
    def __split(values: Tensor, bits: int) -> tuple[Tensor, Tensor]:
        scale = 2.0**bits
        high = (values * scale).round_().div_(scale)
        return high, values - high

    @staticmethod
    def __bisect(centered: Tensor, alpha: float) -> Tensor:
        # Solve in logit units. log1p avoids cancellation as alpha tends to one.
        delta = alpha - 1
        lower = torch.zeros_like(centered[..., :1])
        upper = torch.full_like(lower, math.log(centered.size(-1)))
        for _ in range(55 if centered.dtype == torch.float64 else 26):
            threshold = (lower + upper) * 0.5
            z = (delta * (centered - threshold)).clamp_min(-1)
            mass = (z.log1p() / delta).exp().sum(-1, keepdim=True)
            above = mass > 1
            lower = torch.where(above, threshold, lower)
            upper = torch.where(above, upper, threshold)
        z = (delta * (centered - lower)).clamp_min(-1)
        return (z.log1p() / delta).exp()

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Tensor) -> tuple[Tensor, None]:
        (gradient,) = grad_outputs
        (probabilities,) = ctx.saved_tensors
        if ctx.alpha == 2.0:
            slopes = (probabilities > 0).to(probabilities.dtype)
        else:
            slopes = probabilities.pow(2.0 - ctx.alpha)
        weighted = gradient * slopes
        mass = slopes.sum(dim=-1, keepdim=True)
        mean = weighted.sum(dim=-1, keepdim=True) / mass.masked_fill(mass == 0, 1)
        return (weighted - slopes * mean).to(gradient.dtype), None
