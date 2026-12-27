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
        centered = scores - maximum.masked_fill(empty, 0)
        if alpha == 2.0 or alpha == 1.5:
            probabilities = Entmax.__sorted_projection(centered, alpha)
        else:
            probabilities = Entmax.__bisect(centered, alpha)
        probabilities.masked_fill_(scores.isneginf(), 0)
        # Reproject round-off in long tied rows while keeping empty support exactly zero.
        mass = probabilities.sum(dim=-1, keepdim=True)
        probabilities.div_(mass.masked_fill(empty, 1))
        ctx.save_for_backward(probabilities)
        ctx.alpha = alpha
        return probabilities.to(logits.dtype)

    @staticmethod
    def __sorted_projection(centered: Tensor, alpha: float) -> Tensor:
        # The threshold lies in [-1, 0]. Clipping here avoids squaring infinities.
        scores = (centered * (alpha - 1)).clamp_min(-1)
        ordered = scores.sort(dim=-1, descending=True).values
        rank = torch.arange(
            1, scores.size(-1) + 1, device=scores.device, dtype=scores.dtype
        )
        totals = ordered.cumsum(-1)
        if alpha == 2.0:
            # Sparsemax's threshold maximizes (prefix sum - 1) / prefix size.
            # Counting eligible ranks can admit a rounded tie, changing the
            # derivative by order one even if its probability is tiny.
            threshold = ((totals - 1) / rank).amax(dim=-1, keepdim=True)
            return (scores - threshold).clamp_min(0)
        mean = totals / rank
        scatter = ordered.square().cumsum(-1) - mean * totals
        thresholds = mean - ((1 - scatter).clamp_min(0) / rank).sqrt()
        eligible = (ordered > -1) & (ordered > thresholds)
        index = eligible.sum(dim=-1, keepdim=True).clamp_min(1) - 1
        threshold = thresholds.gather(-1, index).clamp(-1, 0)
        return (scores - threshold).clamp_min(0).square()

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
