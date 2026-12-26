from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import torch
import torch.nn.functional as F
from torch import Tensor

from emperor.layers import LayerState

from .records import VisitFeedback


@dataclass(frozen=True, slots=True)
class _WeightedResidual:
    difference: Tensor
    weight: float
    amplification: float = 1.0

    def peak(self) -> Tensor:
        if not self.difference.numel():
            return self.difference.new_zeros(())
        peak = self.difference.detach().abs().amax()
        return peak if self.amplification == 1 else peak * self.amplification

    def squared_sum(self, dtype: torch.dtype, scale: Tensor | None) -> Tensor:
        residual = self.difference.to(dtype)
        if scale is None and self.amplification == 1:
            return residual.square().sum() * self.weight

        factor = self.amplification if scale is None else self.amplification / scale
        # If even the scaled square rounds to zero, apply the factor after
        # squaring. Its derivative can still be representable, but normalizing
        # it before undoing the scale can round that derivative to zero.
        limits = torch.finfo(dtype)
        cutoff = 0.5 * math.sqrt(limits.tiny * limits.eps) / factor
        tiny = residual.detach().abs() < cutoff
        squares = torch.where(tiny, residual, residual * factor).square()
        squares = torch.where(tiny, squares * (factor * factor), squares)
        return squares.sum() * self.weight


class LocalGradientCoordinator:
    def __init__(
        self,
        visits: list[VisitFeedback],
        memory_elements: Tensor | None,
        metrics: dict[str, Tensor] | None = None,
    ) -> None:
        self.visits = visits
        self.memory_elements = memory_elements
        self.metrics = metrics

    @cached_property
    def element_count(self) -> Tensor:
        return (
            torch.stack(
                [visit.valid.sum() * visit.local.size(-1) for visit in self.visits]
            )
            .sum()
            .clamp_min(1)
        )

    def loss(self) -> Tensor:
        heads = LayerState.sum_losses(
            self.__reconstruction_loss(), self.__memory_loss()
        )
        seeds, returns = self.__signals(heads)
        contributions = [
            self.__feedback(visit, seed, returned)
            for visit, seed, returned in zip(self.visits, seeds, returns, strict=True)
        ]
        backward = torch.stack(contributions).sum()
        return backward if heads is None else heads + backward

    @classmethod
    def readiness_loss(cls, branches: list[tuple[Tensor, float]]) -> Tensor:
        # A pass has one frozen vote policy. Each row, including a revisit,
        # contributes one binary target regardless of branch size.
        margin, weight = branches[0]
        if len(branches) > 1:
            margin = torch.cat([value for value, _ in branches])
        margin = margin.to(torch.promote_types(margin.dtype, torch.float32))
        count = margin.numel()
        if weight > 1:
            return cls.__weighted_readiness(margin, float(weight), count)

        # The signed margin avoids cancellation for either class. Reduce FP32
        # in FP64 so even a sum of near-limit logits fits before division.
        loss = -F.logsigmoid(margin)
        # Log-sigmoid can round a representable positive tail to zero.
        if margin.device.type != "cpu" or float(margin.detach().amax()) > 40:
            loss = torch.where(margin > 40, torch.exp(-margin.clamp_min(40)), loss)
        if loss.dtype == torch.float32 and not loss.is_mps:
            return (loss.mean(dtype=torch.float64) * weight).float()
        # Without a wider type, divide by a power of two only when necessary.
        large = loss.detach().amax() >= torch.finfo(loss.dtype).max / count
        scale = torch.where(large, 1 << (count - 1).bit_length(), 1).to(loss)
        return (loss / scale).sum() * weight / (count / scale)

    @staticmethod
    def __weighted_readiness(margin: Tensor, weight: float, count: int) -> Tensor:
        # Keep the weight in range through backward. Beyond 40, log(1+exp(-x))
        # rounds to exp(-x) in FP64. Fold the weight into its exponent before
        # a very confident prediction can underflow to zero.
        wide = margin if margin.is_mps else margin.double()
        tail = wide > 40
        loss = -F.logsigmoid(wide).masked_fill(tail, 0)
        weighted = (loss / count).sum() * weight
        small = torch.exp(math.log(weight) - wide.clamp_min(40))
        weighted = weighted + small.masked_fill(~tail, 0).sum() / count
        return weighted.to(margin.dtype)

    @classmethod
    def visit_losses(
        cls, visit: VisitFeedback, metrics: dict[str, Tensor]
    ) -> tuple[Tensor | None, Tensor | None]:
        if visit.predictions.empty_response:
            return None, None
        overlap = visit.memory_valid
        count = None
        if overlap is not None:
            count = overlap.sum() * visit.local.size(-1)
            metrics["memory_matches"] = overlap.any(dim=1).sum()
        coordinator = cls([visit], count, metrics)
        heads = LayerState.sum_losses(
            coordinator.__reconstruction_loss(active_only=True),
            coordinator.__memory_loss(active_only=True),
        )
        synthetic = visit.config.synthetic
        auxiliary = visit.predictions.auxiliary
        if auxiliary is not None:
            metrics["private_loss"] = auxiliary.detach()
        if heads is None and (synthetic is None or not synthetic.injection_weight):
            return auxiliary, auxiliary.detach() if auxiliary is not None else None
        (seed,), (incoming,) = coordinator.__signals(heads)
        local = cls.__feedback(visit, seed, incoming, include_sender=False)
        if heads is not None:
            local = heads + local
        outer = local.detach()
        if visit.edge.requires_grad:
            outer = outer + cls.__inject(visit.edge, incoming, ~visit.valid[..., None])
        return local, outer

    def __signals(self, heads: Tensor | None) -> tuple[list[Tensor], list[Tensor]]:
        seeds = self.__local_seeds(heads)
        returns = self.__input_gradients(seeds)
        if self.metrics is not None:
            self.__record_norms(self.metrics, seeds, returns)
        return seeds, returns

    def __input_gradients(self, seeds: list[Tensor]) -> list[Tensor]:
        derivatives = torch.autograd.grad(
            [visit.restored for visit in self.visits],
            [visit.input for visit in self.visits],
            grad_outputs=seeds,
            retain_graph=True,
        )
        return [
            derivative.detach().masked_fill(~visit.valid[..., None], 0)
            for visit, derivative in zip(self.visits, derivatives, strict=True)
        ]

    def __record_norms(
        self, metrics: dict[str, Tensor], seeds: list[Tensor], returns: list[Tensor]
    ) -> None:
        metrics["input_gradient_norm"] = self.__norm(returns)
        metrics["local_seed_norm"] = self.__norm(seeds)
        signals: list[Tensor] = []
        invalid: list[Tensor] = []
        for visit in self.visits:
            if visit.predictions.synthetic is not None:
                signals.append(visit.predictions.synthetic)
                invalid.append(~visit.valid[..., None])
        if signals:
            metrics["synthetic_norm"] = self.__norm(signals, invalid)

    @staticmethod
    def __mask_temporary(temporary: Tensor, invalid: Tensor | None) -> Tensor:
        # Mask only fresh intermediates. Each reduction can release its
        # workspace before the next prediction instead of retaining copies.
        return temporary if invalid is None else temporary.masked_fill_(invalid, 0)

    @classmethod
    @torch.no_grad()
    def __norm(
        cls, values: list[Tensor], invalid: list[Tensor] | None = None
    ) -> Tensor:
        # A custom head can supply discrete feedback. Its norm is still real.
        if any(not value.is_floating_point() for value in values):
            values = [
                value if value.is_floating_point() else value.float()
                for value in values
            ]
        masks = invalid if invalid is not None else [None] * len(values)
        # All FP32 squares fit in FP64, including subnormal inputs.
        if not values[0].is_mps and all(
            value.dtype == torch.float32 for value in values
        ):
            squares = [
                cls.__mask_temporary(value.double(), mask).square_().sum()
                for value, mask in zip(values, masks, strict=True)
            ]
            return torch.stack(squares).sum().sqrt().float()

        # With no wider type, rescale before squaring. Keep true NaN and
        # infinity visible without a device synchronization.
        maxima = [
            cls.__mask_temporary(value.abs(), mask).amax()
            if value.numel()
            else value.new_zeros(())
            for value, mask in zip(values, masks, strict=True)
        ]
        scale = torch.stack(maxima).amax()
        scale = scale.masked_fill((scale == 0) | ~torch.isfinite(scale), 1)
        dtype = torch.promote_types(scale.dtype, torch.float32)
        squares = [
            cls.__mask_temporary(value.to(dtype) / scale, mask).square_().sum()
            for value, mask in zip(values, masks, strict=True)
        ]
        return (torch.stack(squares).sum().sqrt() * scale).to(scale.dtype)

    def __reconstruction_loss(self, *, active_only: bool = False) -> Tensor | None:
        errors: list[_WeightedResidual] = []
        for visit in self.visits:
            config = visit.config.reconstruction
            if config is not None and (not active_only or config.weight):
                prediction = visit.predictions.reconstruction
                assert prediction is not None
                errors.append(
                    self.__error(
                        prediction, visit.input.detach(), visit.valid, config.weight
                    )
                )
        if not errors:
            return None
        reconstruction = self.__mean_squared_error(errors, self.element_count)
        if self.metrics is not None:
            self.metrics["reconstruction_loss"] = reconstruction.detach()
        return reconstruction

    def __memory_loss(self, *, active_only: bool = False) -> Tensor | None:
        if self.memory_elements is None:
            return None
        comparisons: list[_WeightedResidual] = []
        for visit in self.visits:
            prediction = visit.predictions.memory
            if prediction is None:
                continue
            valid = visit.memory_valid
            memory = visit.config.memory
            assert valid is not None and memory is not None
            if active_only and not memory.weight:
                continue
            comparisons.append(
                self.__error(prediction, visit.local, valid, memory.weight)
            )
        if not comparisons:
            return None
        memory_loss = self.__mean_squared_error(comparisons, self.memory_elements)
        if self.metrics is not None:
            self.metrics["memory_loss"] = memory_loss.detach()
        return memory_loss

    @classmethod
    def __error(
        cls, prediction: Tensor, target: Tensor, valid: Tensor, weight: float
    ) -> _WeightedResidual:
        if not weight:
            # Batch mode needs connected zero gradients for disabled heads.
            return _WeightedResidual(prediction[:0] - target[:0], weight)
        # Leave at most unit weight after squaring. Applying amplification
        # later could lose a representable loss to an underflowed square.
        exponent = math.ceil(math.log2(weight) / 2)
        if exponent < 0:
            # Scale before subtraction for opposite near-limit operands.
            dtype = torch.promote_types(prediction.dtype, target.dtype)
            prediction = cls.__scale_by_power(prediction.to(dtype), exponent)
            target = cls.__scale_by_power(target.to(dtype), exponent)
        difference = prediction - target
        # Keep the deferred factor and its square finite even in FP32.
        deferred = min(max(exponent, 0), 63)
        if exponent > deferred:
            difference = cls.__scale_by_power(difference, exponent - deferred)
        remaining_weight = math.ldexp(weight, -2 * exponent)
        return _WeightedResidual(
            difference.masked_fill_(~valid[..., None], 0),
            remaining_weight,
            math.ldexp(1.0, deferred),
        )

    @staticmethod
    def __scale_by_power(value: Tensor, exponent: int) -> Tensor:
        # A finite Python weight can exceed the tensor's representable range.
        # Use only normal, finite multipliers in the forward and backward pass.
        limit = 1 - math.frexp(torch.finfo(value.dtype).tiny)[1]
        while exponent:
            step = max(-limit, min(exponent, limit))
            value = value * math.ldexp(1.0, step)
            exponent -= step
        return value

    @staticmethod
    def __mean_squared_error(errors: list[_WeightedResidual], count: Tensor) -> Tensor:
        # The unnormalized sum may overflow even though its mean fits. Only
        # scale large residuals, keeping the original arithmetic for tiny ones.
        peak = torch.stack([error.peak() for error in errors]).amax()
        elements = sum(error.difference.numel() for error in errors)
        scale = VisitFeedback.square_scale(peak, elements)
        losses = [error.squared_sum(peak.dtype, scale) for error in errors]
        mean = torch.stack(losses).sum() / count
        return mean if scale is None else mean * scale * scale

    def __local_seeds(self, heads: Tensor | None) -> list[Tensor]:
        if heads is None:
            return [self.__synthetic_seed(visit) for visit in self.visits]
        gradients = torch.autograd.grad(
            heads, [visit.local for visit in self.visits], retain_graph=True
        )
        seeds: list[Tensor] = []
        for visit, gradient in zip(self.visits, gradients, strict=True):
            seed = gradient.detach()
            synthetic = visit.config.synthetic
            if synthetic is not None and synthetic.injection_weight:
                seed = seed + self.__synthetic_seed(visit)
            seeds.append(seed)
        return seeds

    def __synthetic_seed(self, visit: VisitFeedback) -> Tensor:
        synthetic = visit.config.synthetic
        prediction = visit.predictions.synthetic
        assert synthetic is not None and prediction is not None
        signal = prediction.detach().masked_fill(~visit.valid[..., None], 0)
        weight = synthetic.injection_weight
        if not signal.is_floating_point():
            # A floating multiplier promotes a discrete hook result before
            # multiplication. With two integers, true division promotes later.
            if type(weight) is int:
                return self.__integer_seed(signal, visit.restored, weight)
            signal = signal.to(torch.get_default_dtype())
        return self.__target_signal(signal, visit.restored, weight, self.element_count)

    def __integer_seed(self, signal: Tensor, target: Tensor, weight: int) -> Tensor:
        # A hook can return integers of any width. Keep exact int64 products
        # until true division, even above the exact range of a double.
        limit = torch.iinfo(torch.int64).max
        dtype = torch.promote_types(torch.get_default_dtype(), target.dtype)
        wide = signal.float() if signal.is_mps else signal.double()
        recovered = self.__weighted_signal(wide, weight, self.element_count).to(dtype)
        if weight > limit:
            return recovered
        integers = signal.long()
        divisor = max(1, weight)
        fits = (integers <= limit // divisor) & (integers >= -((limit + 1) // divisor))
        product = integers.masked_fill(~fits, 0) * weight
        ordinary = product / self.element_count
        return torch.where(fits & ordinary.isfinite(), ordinary, recovered)

    @classmethod
    def __weighted_signal(
        cls, signal: Tensor, weight: float, count: Tensor | None = None
    ) -> Tensor:
        weight = float(weight)
        limits = torch.finfo(signal.dtype)
        if weight and not limits.tiny <= weight <= limits.max:
            # Converting the weight alone can lose precision or its entire range.
            return cls.__rescaled_signal(signal, weight, count)

        product = signal * weight
        if count is None:
            return product
        # Only the fresh, detached product is modified.
        seed = product.div_(count)
        if weight <= 1:
            return seed

        # Preserve the original rounding everywhere the product fits.
        overflow = seed.isinf()
        rescaled = cls.__rescaled_signal(signal, weight, count)
        return torch.where(overflow, rescaled, seed, out=seed)

    @classmethod
    def __rescaled_signal(
        cls, signal: Tensor, weight: float, count: Tensor | None
    ) -> Tensor:
        dtype = torch.promote_types(signal.dtype, torch.float32)
        fraction, exponent = math.frexp(weight)
        if exponent > 0:
            # Divide both operands by 2**64. Every positive int64 count now
            # fits below one, so a representable mean has a finite numerator.
            if count is not None:
                count = count.to(dtype) * (2.0**-64)
                exponent -= 64
            # Keep the multiplier normal and finite even in FP32.
            shift = min(exponent, 64)
            fraction = math.ldexp(fraction, shift)
            exponent -= shift
        weighted = signal.to(dtype) * fraction
        if count is not None:
            weighted.div_(count)
        if exponent:
            weighted = cls.__scale_by_power(weighted, exponent)
        return weighted.to(signal.dtype)

    @classmethod
    def __target_signal(
        cls, signal: Tensor, target: Tensor, weight: float, count: Tensor | None = None
    ) -> Tensor:
        product = cls.__weighted_signal(signal, weight, count)
        dtype = torch.promote_types(signal.dtype, target.dtype)
        if dtype == signal.dtype or (weight == 1 and count is None):
            return product
        # Either direction may have a wider receiver. Preserve ordinary
        # rounding and recover only products that overflowed or became zero.
        widened = cls.__weighted_signal(signal.to(dtype), weight, count)
        return torch.where(product.isinf() | (product == 0), widened, product)

    @classmethod
    def __feedback(
        cls,
        visit: VisitFeedback,
        seed: Tensor,
        incoming: Tensor,
        *,
        include_sender: bool = True,
    ) -> Tensor:
        invalid = ~visit.valid[..., None]
        contribution = cls.__inject(visit.restored, seed, invalid)
        if include_sender and visit.edge.requires_grad:
            contribution = contribution + cls.__inject(visit.edge, incoming, invalid)
        synthetic = visit.config.synthetic
        if synthetic is not None and synthetic.return_weight:
            prediction = visit.predictions.synthetic
            assert prediction is not None
            if prediction.is_floating_point():
                returned = cls.__target_signal(
                    incoming, prediction, synthetic.return_weight
                )
                contribution = contribution + cls.__inject(
                    prediction, returned, invalid
                )
        if visit.predictions.auxiliary is not None:
            contribution = contribution + visit.predictions.auxiliary
        return contribution

    @staticmethod
    def __inject(output: Tensor, seed: Tensor, invalid: Tensor) -> Tensor:
        # Padding can contain NaN or infinity even when its seed is zero.
        difference = output - output.detach()
        return (difference.masked_fill_(invalid, 0) * seed.detach()).sum()
