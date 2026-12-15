from __future__ import annotations

from functools import cached_property

import torch
from torch import Tensor

from emperor.layers import LayerState

from .records import VisitFeedback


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
            outer = outer + cls.__inject(visit.edge, incoming)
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
        signals = [
            visit.predictions.synthetic
            for visit in self.visits
            if visit.predictions.synthetic is not None
        ]
        if signals:
            metrics["synthetic_norm"] = self.__norm(signals)

    @staticmethod
    def __norm(values: tuple[Tensor, ...] | list[Tensor]) -> Tensor:
        return (
            torch.stack([value.detach().square().sum() for value in values])
            .sum()
            .sqrt()
        )

    def __reconstruction_loss(self, *, active_only: bool = False) -> Tensor | None:
        errors: list[Tensor] = []
        for visit in self.visits:
            config = visit.config.reconstruction
            if config is not None and (not active_only or config.weight):
                error = visit.reconstruction_error
                assert error is not None
                errors.append(error.sum() * config.weight)
        if not errors:
            return None
        reconstruction = torch.stack(errors).sum() / self.element_count
        if self.metrics is not None:
            self.metrics["reconstruction_loss"] = reconstruction.detach()
        return reconstruction

    def __memory_loss(self, *, active_only: bool = False) -> Tensor | None:
        if self.memory_elements is None:
            return None
        comparisons: list[Tensor] = []
        for visit in self.visits:
            prediction = visit.predictions.memory
            if prediction is None:
                continue
            valid = visit.memory_valid
            memory = visit.config.memory
            assert valid is not None and memory is not None
            if active_only and not memory.weight:
                continue
            difference = (prediction - visit.local).masked_fill(~valid[..., None], 0)
            comparisons.append(difference.square().sum() * memory.weight)
        if not comparisons:
            return None
        memory_loss = torch.stack(comparisons).sum() / self.memory_elements
        if self.metrics is not None:
            self.metrics["memory_loss"] = memory_loss.detach()
        return memory_loss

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
        return signal * synthetic.injection_weight / self.element_count

    @classmethod
    def __feedback(
        cls,
        visit: VisitFeedback,
        seed: Tensor,
        incoming: Tensor,
        *,
        include_sender: bool = True,
    ) -> Tensor:
        contribution = cls.__inject(
            visit.restored.masked_fill(~visit.valid[..., None], 0), seed
        )
        if include_sender and visit.edge.requires_grad:
            contribution = contribution + cls.__inject(visit.edge, incoming)
        synthetic = visit.config.synthetic
        if synthetic is not None and synthetic.return_weight:
            prediction = visit.predictions.synthetic
            assert prediction is not None
            contribution = contribution + cls.__inject(
                prediction, incoming * synthetic.return_weight
            )
        if visit.predictions.auxiliary is not None:
            contribution = contribution + visit.predictions.auxiliary
        return contribution

    @staticmethod
    def __inject(output: Tensor, seed: Tensor) -> Tensor:
        return ((output - output.detach()) * seed.detach()).sum()
