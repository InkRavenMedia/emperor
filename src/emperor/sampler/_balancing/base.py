from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Self

import torch
from torch import Tensor, nn

from emperor.sampler._balancing.validation import (
    BalanceConfigValidator,
    RoutingBatchValidator,
)


@dataclass(frozen=True)
class GainConfig:
    VALIDATOR = BalanceConfigValidator

    gain: float = 0.001

    def __post_init__(self) -> None:
        self.validate_gain(self.gain)

    @classmethod
    def validate_gain(cls, gain: float) -> None:
        cls.VALIDATOR.validate_gain(gain)


class RoutingBatch:
    VALIDATOR = RoutingBatchValidator

    _active: ContextVar[RoutingBatch | None] = ContextVar("routing_batch", default=None)

    def __init__(self, training: bool) -> None:
        self.training = training
        self.observations: dict[RoutingPolicy, list[Tensor]] = {}

    @staticmethod
    def in_backward() -> bool:
        """Includes checkpoint replay, even outside a routing collection scope."""
        return torch._C._current_graph_task_id() != -1  # pyright: ignore[reportPrivateUsage]

    @classmethod
    @contextmanager
    def collect(cls, training: bool = True) -> Generator[None, None, None]:
        if (cls._active.get() is not None and training) or cls.in_backward():
            yield
            return
        batch = cls(training)
        token = cls._active.set(batch)
        try:
            yield
            with torch.no_grad():
                for owner, values in batch.observations.items():
                    owner.update(torch.cat(values))
        finally:
            cls._active.reset(token)

    @classmethod
    def recomputing(cls) -> bool:
        if not cls.in_backward():
            return False
        cls.VALIDATOR.validate_active_batch(cls._active.get())
        return True

    @classmethod
    def starting_prices(cls, owner: RoutingPolicy, prices: Tensor) -> Tensor:
        batch = cls._active.get()
        pending = batch.observations.get(owner) if batch is not None else None
        if cls.recomputing():
            cls.VALIDATOR.validate_price_replay(pending)
            return prices
        return pending[-1][0] if pending else prices

    @classmethod
    def record(cls, owner: RoutingPolicy, observation: Tensor) -> None:
        if not owner.training or not torch.is_grad_enabled() or not observation.numel():
            return
        batch = cls._active.get()
        if cls.recomputing():
            cls.VALIDATOR.validate_replayed_observation(batch, owner)
            return
        if batch is None:
            with torch.no_grad():
                owner.update(observation.detach())
        elif batch.training:
            batch.observations.setdefault(owner, []).append(observation.detach())


class RoutingPolicy(nn.Module):
    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> Self:
        original = dict(self.named_buffers(recurse=False))
        super()._apply(fn, recurse)
        for name, value in original.items():
            current = getattr(self, name)
            if current.dtype in (torch.float16, torch.bfloat16):
                setattr(
                    self, name, value.to(device=current.device, dtype=torch.float32)
                )
        return self

    def update(self, observation: Tensor) -> None:
        raise NotImplementedError


class BiasBalance(RoutingPolicy):
    bias: Tensor
    live_normalization = False

    def __init__(self, width: int) -> None:
        super().__init__()
        self.register_buffer("bias", torch.zeros(width))

    def scores(self, logits: Tensor) -> Tensor:
        return logits.sigmoid()

    def ranking_scores(self, logits: Tensor, scores: Tensor) -> Tensor:
        return scores

    def observation(self, ranked: Tensor, scores: Tensor, indices: Tensor) -> Tensor:
        return indices

    def forward(
        self, logits: Tensor, k: int, mask: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        if self.training and torch.is_grad_enabled():
            RoutingBatch.recomputing()
        scores = self.scores(logits)
        if k == logits.size(1) and k > 1:
            return scores, None
        original = self.ranking_scores(logits.detach(), scores.detach())
        ranked = original + self.bias
        indices = ranked.argsort(dim=1, descending=True, stable=True)[:, :k]
        values = scores.gather(1, indices)
        if k < scores.size(1) and self.training and torch.is_grad_enabled():
            observed = self.observation(ranked, original, indices)
            if mask is not None:
                observed = observed[mask[:, 0] != 0]
            from emperor.supervision import SupervisionContext

            scope = SupervisionContext.current()
            if scope is not None:
                groups = scope.row_groups(logits.size(0))
                if groups is not None:
                    observed = observed[
                        (groups if mask is None else groups[mask[:, 0] != 0]) == 0
                    ]
            RoutingBatch.record(self, observed)
        return values, indices

    def relative_error(self, indices: Tensor) -> Tensor:
        counts = self.counts(indices)
        return 1.0 - counts.to(self.bias.dtype) * counts.numel() / indices.numel()

    def counts(self, indices: Tensor) -> Tensor:
        flat = indices.reshape(-1)
        return flat.new_zeros(self.bias.numel()).scatter_add_(
            0, flat, torch.ones_like(flat)
        )
