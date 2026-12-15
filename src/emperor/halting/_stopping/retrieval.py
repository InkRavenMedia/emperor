from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from .reference import ExitIdentity, ExitReference, ReferenceRun


@dataclass(frozen=True)
class RetrievalExitConfig:
    neighbors: int = 12
    confidence_threshold: float = 0.9

    def __post_init__(self) -> None:
        if type(self.neighbors) is not int or self.neighbors < 1:
            raise ValueError("neighbors must be a positive integer.")
        if (
            type(self.confidence_threshold) not in (int, float)
            or not 0 <= self.confidence_threshold <= 1
        ):
            raise ValueError("confidence_threshold must be in [0,1].")

    def index(
        self,
        identity: ExitIdentity,
        ids: tuple[str, ...],
        keys: Tensor,
        logits: Tensor,
        labels: Tensor,
    ) -> RetrievalIndex:
        log_p = identity.labeled(ids, logits, labels)
        if (
            keys.ndim != 2
            or keys.size(0) != len(ids)
            or not keys.size(1)
            or len(ids) < self.neighbors
        ):
            raise ValueError("Expected enough aligned reference embeddings.")
        if not keys.is_floating_point() or not keys.isfinite().all():
            raise ValueError("Invalid reference embeddings.")
        confidence, classes = log_p.exp().max(-1)
        usable = (classes == labels[:, None]) & (
            confidence >= self.confidence_threshold
        )
        return RetrievalIndex(
            identity,
            ids,
            self,
            keys.detach().clone(),
            confidence.masked_fill(~usable, 0),
        )


class RetrievalRun(ReferenceRun):
    def __init__(self, index: RetrievalIndex, size: int) -> None:
        super().__init__(index.identity, size)
        self.index = index

    @torch.no_grad()
    def select(self, queries: Tensor) -> Tensor:
        if (
            queries.ndim != 2
            or queries.size(0) != self.size
            or queries.size(1) != self.index.keys.size(1)
            or not queries.is_floating_point()
            or not queries.isfinite().all()
        ):
            raise ValueError("Incompatible query embeddings.")
        keys = self.index.keys.to(queries.device, torch.float64)
        distances = torch.cdist(
            queries.double(), keys, compute_mode="donot_use_mm_for_euclid_dist"
        ).square()
        if not distances.isfinite().all():
            raise ValueError("Nonfinite retrieval distance.")
        nearest = distances.argsort(dim=1, stable=True)[
            :, : self.index.policy.neighbors
        ]
        selected = distances.gather(1, nearest)
        weights = torch.where(
            selected == 0,
            1.0,
            selected[:, :1] / selected.clamp_min(torch.finfo(selected.dtype).tiny),
        )
        scores = (
            weights.unsqueeze(-1) * self.index.votes.to(queries.device)[nearest]
        ).sum(1)
        return (scores.argmax(1) + 1).masked_fill(~scores.any(1), self.identity.cap)

    def enter(self, owner: nn.Module, hidden: Tensor, cap: int) -> None:
        super().enter(owner, hidden, cap)
        self.planned = self.select(hidden.flatten(1))

    def update(
        self,
        hidden: Tensor,
        active: Tensor,
        padding: Tensor | None,
        readout: Callable[[Tensor, Tensor | None], Tensor],
    ) -> Tensor:
        self.step += 1
        self.depths = self.depths.to(active.device).masked_fill(
            active & (self.planned == self.step), self.step
        )
        return self.depths > 0


@dataclass(frozen=True)
class RetrievalIndex(ExitReference[RetrievalRun]):
    policy: RetrievalExitConfig
    keys: Tensor
    votes: Tensor
    _digest: bytes = field(init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if (
            self.keys.ndim != 2
            or self.keys.size(0) != len(self.ids)
            or not self.keys.size(1)
            or len(self.ids) < self.policy.neighbors
            or self.votes.shape != (len(self.ids), self.identity.cap)
        ):
            raise ValueError("Mismatched retrieval index shapes.")
        if (
            any(
                not t.is_floating_point() or t.requires_grad or not t.isfinite().all()
                for t in (self.keys, self.votes)
            )
            or not (
                (self.votes == 0)
                | ((self.votes >= self.policy.confidence_threshold) & (self.votes <= 1))
            ).all()
        ):
            raise ValueError("Invalid retrieval data.")

        object.__setattr__(self, "_digest", self._fingerprint())

    def _fingerprint(self) -> bytes:
        digest = hashlib.sha256()
        for value in (self.keys, self.votes):
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(
                value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            )
        return digest.digest()

    def _start(self, size: int) -> RetrievalRun:
        if self._fingerprint() != self._digest:
            raise ValueError("Retrieval index was modified after construction.")
        return RetrievalRun(self, size)
