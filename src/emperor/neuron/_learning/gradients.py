from __future__ import annotations

import torch
from torch import Tensor

from .records import VisitFeedback


class LocalGradientCoordinator:
    def __init__(
        self, visits: list[VisitFeedback], metrics: dict[str, Tensor] | None = None
    ):
        self.visits = visits
        self.metrics = metrics
        self.element_count = (
            torch.stack([visit.valid.sum() * visit.local.size(-1) for visit in visits])
            .sum()
            .clamp_min(1)
        )

    def loss(self) -> Tensor:
        heads = self.__head_loss()
        gradients = torch.autograd.grad(
            heads, [visit.local for visit in self.visits], retain_graph=True
        )
        seeds = [
            self.__local_seed(visit, gradient)
            for visit, gradient in zip(self.visits, gradients, strict=True)
        ]
        derivatives = torch.autograd.grad(
            [visit.restored for visit in self.visits],
            [visit.input for visit in self.visits],
            grad_outputs=seeds,
            retain_graph=True,
        )
        returns = [
            derivative.detach().masked_fill(~visit.valid[..., None], 0)
            for visit, derivative in zip(self.visits, derivatives, strict=True)
        ]
        if self.metrics is not None:
            self.metrics["input_gradient_norm"] = self.__norm(returns)
            self.metrics["local_seed_norm"] = self.__norm(seeds)
            signals = [
                v.predictions.synthetic
                for v in self.visits
                if v.predictions.synthetic is not None
            ]
            if signals:
                self.metrics["synthetic_norm"] = self.__norm(signals)
        contributions = [
            self.__feedback(visit, seed, returned)
            for visit, seed, returned in zip(self.visits, seeds, returns, strict=True)
        ]
        return heads + torch.stack(contributions).sum()

    @staticmethod
    def __norm(values: tuple[Tensor, ...] | list[Tensor]) -> Tensor:
        return (
            torch.stack([value.detach().square().sum() for value in values])
            .sum()
            .sqrt()
        )

    def __head_loss(self) -> Tensor:
        errors = torch.stack(
            [
                visit.reconstruction_error.sum() * visit.config.reconstruction.weight
                for visit in self.visits
            ]
        )
        reconstruction = errors.sum() / self.element_count
        if self.metrics is not None:
            self.metrics["reconstruction_loss"] = reconstruction.detach()
            self.metrics["memory_elements"] = self.element_count.new_zeros(())
        comparisons: list[Tensor] = []
        counts: list[Tensor] = []
        for visit in self.visits:
            prediction = visit.predictions.memory
            if prediction is None:
                continue
            valid = visit.memory_valid
            memory = visit.config.memory
            assert valid is not None and memory is not None
            difference = (prediction - visit.local).masked_fill(~valid[..., None], 0)
            comparisons.append(difference.square().sum() * memory.weight)
            counts.append(valid.sum() * visit.local.size(-1))
        if not comparisons:
            return reconstruction
        denominator = torch.stack(counts).sum().clamp_min(1)
        memory_loss = torch.stack(comparisons).sum() / denominator
        if self.metrics is not None:
            self.metrics["memory_elements"] = denominator
            self.metrics["memory_loss"] = memory_loss.detach()
        return reconstruction + memory_loss

    def __local_seed(self, visit: VisitFeedback, gradient: Tensor) -> Tensor:
        synthetic = visit.config.synthetic
        if synthetic is None or synthetic.injection_weight == 0:
            return gradient.detach()
        prediction = visit.predictions.synthetic
        assert prediction is not None
        signal = prediction.detach().masked_fill(~visit.valid[..., None], 0)
        return (
            gradient.detach() + signal * synthetic.injection_weight / self.element_count
        )

    @classmethod
    def __feedback(cls, visit: VisitFeedback, seed: Tensor, incoming: Tensor) -> Tensor:
        contribution = cls.__inject(
            visit.restored.masked_fill(~visit.valid[..., None], 0), seed
        )
        if visit.edge.requires_grad:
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
